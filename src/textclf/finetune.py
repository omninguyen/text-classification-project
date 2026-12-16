"""(4) Huấn luyện (fine-tune) mô hình phân loại văn bản dựa trên BERT hoặc SLM.

- BERT / DistilBERT: fine-tune **toàn bộ** tham số + lớp phân loại mới.
- SLM (vd. Qwen2.5-0.5B): mô hình decoder nhỏ, gắn đầu phân loại (``score``) lên token cuối
  và fine-tune hiệu quả bằng **LoRA** — chỉ học ~1% tham số.

Cả hai dùng ``transformers.Trainer``: đánh giá trên tập validation sau mỗi epoch và giữ lại
checkpoint có accuracy validation cao nhất. Tập test chỉ dùng để dự đoán cuối cùng.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score

from .config import ID2LABEL, LABEL2ID, LABELS, MODELS_DIR, SEED
from .evaluation import FAMILY_FINETUNE, MethodResult


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class FineTuneConfig:
    method_id: str
    name: str
    model_name: str
    learning_rate: float = 5e-5
    num_epochs: int = 3
    batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 64
    lora: LoraSettings | None = None
    seed: int = SEED

    @property
    def output_dir(self) -> Path:
        return MODELS_DIR / self.method_id


@dataclass
class FineTuneOutput:
    trainer: object
    tokenizer: object
    history: pd.DataFrame
    train_time_s: float
    result: MethodResult | None = None


def load_model_and_tokenizer(cfg: FineTuneConfig):
    """Mô hình pre-train + đầu phân loại 6 nhãn (khởi tạo ngẫu nhiên), có/không LoRA."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:  # mô hình decoder thường không có pad token
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if cfg.lora is not None:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=cfg.lora.r, lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout, target_modules=cfg.lora.target_modules,
        )
        model = get_peft_model(model, lora_config)  # đầu phân loại `score` vẫn được học đầy đủ
    return model, tokenizer


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """(tổng số tham số, số tham số được huấn luyện)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def to_dataset(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_dict({"text": df["text"].tolist(),
                            "label": [LABEL2ID[label] for label in df["label"]]})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, pred),
            "macro_f1": f1_score(labels, pred, average="macro")}


def train(cfg: FineTuneConfig, splits) -> FineTuneOutput:
    """Fine-tune trên train, chọn epoch tốt nhất theo accuracy validation."""
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
    from transformers.trainer_callback import PrinterCallback

    set_seed(cfg.seed)
    model, tokenizer = load_model_and_tokenizer(cfg)
    train_ds = to_dataset(splits.train, tokenizer, cfg.max_length)
    val_ds = to_dataset(splits.val, tokenizer, cfg.max_length)

    # Tự tính số bước warmup (số nguyên) để chạy được với cả transformers 4.x và 5.x.
    total_steps = math.ceil(len(train_ds) / cfg.batch_size) * cfg.num_epochs
    args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=cfg.num_epochs,
        weight_decay=cfg.weight_decay,
        warmup_steps=int(cfg.warmup_ratio * total_steps),
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=cfg.seed,
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.remove_callback(PrinterCallback)  # lịch sử huấn luyện được trả về dạng bảng
    t0 = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - t0
    return FineTuneOutput(trainer, tokenizer, training_history(trainer), train_time)


def training_history(trainer) -> pd.DataFrame:
    """Loss train/val và accuracy/macro-F1 validation theo epoch."""
    rows: dict[float, dict] = {}
    for log in trainer.state.log_history:
        epoch = round(log.get("epoch", 0))
        row = rows.setdefault(epoch, {"epoch": epoch})
        if "loss" in log:
            row["train_loss"] = log["loss"]
        if "eval_loss" in log:
            row.update(val_loss=log["eval_loss"], val_accuracy=log["eval_accuracy"],
                       val_macro_f1=log["eval_macro_f1"])
    df = pd.DataFrame(rows.values())
    return df[df["epoch"] > 0].round(4).reset_index(drop=True)


@torch.inference_mode()
def predict_proba(model, tokenizer, texts: list[str], batch_size: int = 64,
                  max_length: int = 64) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start : start + batch_size], truncation=True,
                        max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(model.device) for k, v in enc.items()}
        probs.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probs)


def run(cfg: FineTuneConfig, splits) -> FineTuneOutput:
    """Huấn luyện + dự đoán tập test -> FineTuneOutput (kèm MethodResult)."""
    out = train(cfg, splits)
    model = out.trainer.model
    texts = splits.test["text"].tolist()
    t0 = time.perf_counter()
    proba = predict_proba(model, out.tokenizer, texts, max_length=cfg.max_length)
    infer_time = time.perf_counter() - t0
    total, trainable = count_parameters(model)
    best = out.history.loc[out.history["val_accuracy"].idxmax()]
    out.result = MethodResult(
        method_id=cfg.method_id,
        name=cfg.name,
        family=FAMILY_FINETUNE,
        texts=texts,
        y_true=splits.test["label"].tolist(),
        y_pred=[LABELS[i] for i in proba.argmax(axis=1)],
        proba=np.round(proba, 4).tolist(),
        train_time_s=round(out.train_time_s, 1),
        infer_time_s=round(infer_time, 3),
        n_params=total,
        n_trainable_params=trainable,
        params={
            "model_name": cfg.model_name,
            "learning_rate": cfg.learning_rate,
            "epochs": cfg.num_epochs,
            "batch_size": cfg.batch_size,
            "lora": None if cfg.lora is None else vars(cfg.lora),
            "best_epoch": int(best["epoch"]),
            "val_accuracy": float(best["val_accuracy"]),
        },
    )
    return out


def save_model(out: FineTuneOutput, path: Path) -> None:
    """Lưu mô hình tốt nhất (với LoRA: chỉ lưu adapter + đầu phân loại)."""
    out.trainer.save_model(str(path))
