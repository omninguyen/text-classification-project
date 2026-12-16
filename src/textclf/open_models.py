"""(3) Phân loại văn bản bằng các mô hình mở (trọng số công khai trên HuggingFace).

Ba cách dùng mô hình mở mà **không fine-tune** mô hình:

1. :class:`EmbeddingClassifier` — mô hình embedding câu (Sentence-Transformers) giữ nguyên,
   chỉ học thêm một Logistic Regression trên vector câu.
2. :class:`NLIZeroShotClassifier` — zero-shot bằng mô hình NLI (BART-large-MNLI): mỗi nhãn
   thành một giả thuyết "This question asks for ...", nhãn có xác suất *entailment* cao nhất thắng.
3. :class:`LocalLLMClassifier` — prompt một LLM mở dạng instruct (Qwen2.5-Instruct) chạy local,
   zero-shot hoặc few-shot, dùng chung prompt với LLM qua API (``prompts.py``).
"""

from __future__ import annotations

import copy
import inspect
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from .classical import logistic_regression
from .config import LABEL_VERBALIZERS, LABELS, SEED
from .prompts import SYSTEM_PROMPT, build_turns


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------------------
# 1. Embedding + Logistic Regression
# --------------------------------------------------------------------------------------
class EmbeddingClassifier:
    """Embedding câu (đóng băng) + Logistic Regression; C chọn trên tập validation."""

    def __init__(self, model_name: str, c_grid=(0.3, 1, 3, 10, 30, 100), batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.c_grid = c_grid
        self.batch_size = batch_size
        self.clf: LogisticRegression | None = None
        self.val_scores: dict[float, float] = {}

    @property
    def n_params(self) -> int:
        return count_parameters(self.encoder)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        )

    def fit(self, train_texts, train_labels, val_texts, val_labels) -> "EmbeddingClassifier":
        x_train, x_val = self.encode(train_texts), self.encode(val_texts)
        for c in self.c_grid:
            clf = logistic_regression(c, max_iter=3000).fit(x_train, train_labels)
            self.val_scores[c] = float(np.mean(clf.predict(x_val) == np.asarray(val_labels)))
        self.best_c = max(self.val_scores, key=self.val_scores.get)
        self.clf = logistic_regression(self.best_c, max_iter=3000).fit(x_train, train_labels)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        proba = self.clf.predict_proba(self.encode(texts))
        order = [list(self.clf.classes_).index(label) for label in LABELS]
        return proba[:, order]

    def predict(self, texts) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts).argmax(axis=1)]


# --------------------------------------------------------------------------------------
# 2. Zero-shot bằng NLI
# --------------------------------------------------------------------------------------
class NLIZeroShotClassifier:
    """Zero-shot classification bằng mô hình Natural Language Inference.

    Với mỗi câu hỏi (premise) và mỗi nhãn, tạo giả thuyết từ ``template`` và lời mô tả nhãn
    (``verbalizers``); lấy logit *entailment* của 6 giả thuyết rồi softmax để ra xác suất nhãn.
    """

    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        template: str = "This question asks for {}.",
        verbalizers: dict[str, str] = LABEL_VERBALIZERS,
        batch_size: int = 8,
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.verbalizers = verbalizers
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.entail_id = label2id["entailment"]
        self.set_template(template)

    def set_template(self, template: str) -> None:
        """Đổi mẫu giả thuyết, vd. ``"This question asks for {}."``."""
        self.template = template
        self.hypotheses = [template.format(self.verbalizers[label]) for label in LABELS]

    @property
    def n_params(self) -> int:
        return count_parameters(self.model)

    @torch.inference_mode()
    def predict_proba(self, texts) -> np.ndarray:
        texts = list(texts)
        scores = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            premises = [t for t in batch for _ in LABELS]
            hypotheses = self.hypotheses * len(batch)
            enc = self.tokenizer(premises, hypotheses, return_tensors="pt", padding=True,
                                 truncation=True)
            logits = self.model(**enc).logits[:, self.entail_id]
            scores.append(logits.view(len(batch), len(LABELS)).float().numpy())
        return _softmax(np.concatenate(scores))

    def predict(self, texts) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts).argmax(axis=1)]


# --------------------------------------------------------------------------------------
# 3. LLM mở (instruct) chạy local
# --------------------------------------------------------------------------------------
class LocalLLMClassifier:
    """Prompt một LLM mở dạng chat/instruct và chỉ cho phép trả lời 1 trong 6 nhãn.

    Thay vì sinh văn bản tự do rồi parse, ta đọc phân phối xác suất của **token đầu tiên**
    trong câu trả lời và chỉ so sánh 6 token mở đầu của 6 nhãn (constrained decoding).
    Cách này cho kết quả tất định, luôn hợp lệ và có xác suất cho từng nhãn.

    Phần đầu prompt (system prompt + ví dụ few-shot) giống nhau cho mọi câu hỏi nên chỉ
    chạy qua mô hình 1 lần và tái sử dụng KV-cache, giúp chạy được trên CPU.
    """

    PLACEHOLDER = "<<QUESTION>>"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        few_shot: pd.DataFrame | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        dtype: torch.dtype = torch.float32,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.few_shot = few_shot
        self.system_prompt = system_prompt
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).eval()
        # transformers 5.x đổi tên tham số/thuộc tính KV-cache từ past_key_values thành cache.
        forward_params = inspect.signature(self.model.forward).parameters
        self._cache_arg = "cache" if "cache" in forward_params else "past_key_values"

        self.label_token_ids = [
            self.tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS
        ]
        if len(set(self.label_token_ids)) != len(LABELS):
            raise ValueError("Các nhãn có token đầu trùng nhau, không dùng được cách chấm điểm này")

        template = self.render_prompt(self.PLACEHOLDER)
        self.prefix_text, self.suffix_text = template.split(self.PLACEHOLDER)
        self.prefix_ids = self._tokenize(self.prefix_text)
        self._prefix_cache = None

    @property
    def n_params(self) -> int:
        return count_parameters(self.model)

    def render_prompt(self, question: str) -> str:
        """Prompt đầy đủ (dạng văn bản sau khi áp chat template) cho 1 câu hỏi."""
        messages = [{"role": "system", "content": self.system_prompt},
                    *build_turns(question, self.few_shot)]
        return self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)

    def _tokenize(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    @torch.inference_mode()
    def _prefix_cache_copy(self):
        if self._prefix_cache is None:
            out = self.model(input_ids=self.prefix_ids, use_cache=True)
            self._prefix_cache = getattr(out, self._cache_arg)
        return copy.deepcopy(self._prefix_cache)

    @torch.inference_mode()
    def score(self, question: str) -> np.ndarray:
        """Logit của 6 nhãn cho 1 câu hỏi."""
        suffix_ids = self._tokenize(question + self.suffix_text)
        attention = torch.ones(1, self.prefix_ids.shape[1] + suffix_ids.shape[1], dtype=torch.long)
        out = self.model(input_ids=suffix_ids, attention_mask=attention, use_cache=True,
                         **{self._cache_arg: self._prefix_cache_copy()})
        return out.logits[0, -1, self.label_token_ids].float().numpy()

    def check_prefix_tokenization(self, question: str) -> bool:
        """Kiểm tra tách token prefix/suffix riêng cho kết quả giống tách cả prompt."""
        full = self._tokenize(self.render_prompt(question))
        split = torch.cat([self.prefix_ids, self._tokenize(question + self.suffix_text)], dim=1)
        return torch.equal(full, split)

    def predict_proba(self, texts) -> np.ndarray:
        return _softmax(np.stack([self.score(t) for t in texts]))

    def predict(self, texts) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts).argmax(axis=1)]


def timed(fn, *args, **kwargs):
    """Chạy ``fn`` và trả về (kết quả, số giây)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def result_from_proba(
    method_id: str,
    name: str,
    splits,
    proba: np.ndarray,
    *,
    infer_time_s: float,
    train_time_s: float | None,
    n_params: int,
    n_trainable_params: int,
    uses_train_data: bool,
    params: dict,
):
    """Đóng gói xác suất dự đoán trên tập test thành :class:`MethodResult`."""
    from .evaluation import FAMILY_OPEN, MethodResult

    return MethodResult(
        method_id=method_id,
        name=name,
        family=FAMILY_OPEN,
        texts=splits.test["text"].tolist(),
        y_true=splits.test["label"].tolist(),
        y_pred=[LABELS[i] for i in proba.argmax(axis=1)],
        proba=np.round(proba, 4).tolist(),
        train_time_s=None if train_time_s is None else round(train_time_s, 2),
        infer_time_s=round(infer_time_s, 3),
        n_params=n_params,
        n_trainable_params=n_trainable_params,
        uses_train_data=uses_train_data,
        params=params,
    )
