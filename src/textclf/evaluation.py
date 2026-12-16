"""Đánh giá thống nhất cho mọi phương pháp.

Mỗi phương pháp lưu dự đoán trên tập test vào ``results/predictions/<method_id>.json``
(dạng :class:`MethodResult`). Notebook so sánh đọc lại các file này và tính metric bằng
cùng một hàm, nên kết quả giữa các phương pháp so sánh được với nhau.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .config import LABELS, PREDICTIONS_DIR

FAMILY_CLASSICAL = "1. Truyền thống"
FAMILY_API = "2. API LLM / Decision model"
FAMILY_OPEN = "3. Mô hình mở (không fine-tune)"
FAMILY_FINETUNE = "4. Fine-tune BERT / SLM"
FAMILIES = [FAMILY_CLASSICAL, FAMILY_API, FAMILY_OPEN, FAMILY_FINETUNE]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Accuracy, macro-F1 và weighted-F1 trên 6 nhãn (nhãn lạ/None tính là sai)."""
    y_pred = [p if p in LABELS else "INVALID" for p in y_pred]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
        ),
    }


def per_class_table(y_true: list[str], y_pred: list[str]) -> pd.DataFrame:
    """Precision / recall / F1 / support theo từng nhãn."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    return pd.DataFrame(
        {"precision": p, "recall": r, "f1": f, "support": s}, index=LABELS
    ).round(3)


def print_report(y_true: list[str], y_pred: list[str], title: str = "") -> None:
    """In classification report + confusion matrix dạng văn bản."""
    m = compute_metrics(y_true, y_pred)
    header = f"{title} — " if title else ""
    print(f"{header}accuracy = {m['accuracy']:.4f} | macro-F1 = {m['macro_f1']:.4f}\n")
    print(classification_report(y_true, y_pred, labels=LABELS, digits=3, zero_division=0))
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=LABELS),
        index=[f"thật:{label}" for label in LABELS],
        columns=[f"đoán:{label}" for label in LABELS],
    )
    print(cm.to_string())


def errors_table(texts: list[str], y_true: list[str], y_pred: list[str]) -> pd.DataFrame:
    """Các câu bị phân loại sai."""
    df = pd.DataFrame({"text": texts, "gold": y_true, "pred": y_pred})
    return df[df["gold"] != df["pred"]].reset_index(drop=True)


@dataclass
class MethodResult:
    """Dự đoán của 1 phương pháp trên tập test, kèm thông tin để so sánh."""

    method_id: str
    name: str
    family: str
    texts: list[str]
    y_true: list[str]
    y_pred: list[str]
    proba: list[list[float]] | None = None  # xác suất theo thứ tự LABELS (nếu có)
    train_time_s: float | None = None  # thời gian huấn luyện / tinh chỉnh (giây)
    infer_time_s: float | None = None  # tổng thời gian dự đoán cả tập test (giây)
    n_params: int | None = None  # số tham số mô hình (nếu biết)
    n_trainable_params: int | None = None  # số tham số được cập nhật khi huấn luyện
    uses_train_data: bool = True  # False với zero-shot
    notes: str = ""
    params: dict = field(default_factory=dict)
    environment: str = field(
        default_factory=lambda: f"{platform.machine()} CPU, Python {platform.python_version()}"
    )
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def __post_init__(self) -> None:
        if not (len(self.texts) == len(self.y_true) == len(self.y_pred)):
            raise ValueError("texts, y_true, y_pred phải cùng độ dài")

    @property
    def metrics(self) -> dict[str, float]:
        return compute_metrics(self.y_true, self.y_pred)

    def summary(self) -> dict:
        n = len(self.y_true)
        row = {
            "method_id": self.method_id,
            "Phương pháp": self.name,
            "Nhóm": self.family,
            **self.metrics,
            "train_time_s": self.train_time_s,
            "infer_ms_per_q": None if self.infer_time_s is None else 1000 * self.infer_time_s / n,
            "n_params": self.n_params,
            "n_trainable_params": self.n_trainable_params,
            "uses_train_data": self.uses_train_data,
        }
        return row

    def save(self, directory: Path = PREDICTIONS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.method_id}.json"
        data = asdict(self)
        data["metrics"] = {k: round(v, 4) for k, v in self.metrics.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1, default=_to_builtin)
        return path

    @classmethod
    def load(cls, path: Path) -> "MethodResult":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data.pop("metrics", None)
        return cls(**data)


def _to_builtin(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Không serialize được {type(obj)}")


def load_results(directory: Path = PREDICTIONS_DIR) -> list[MethodResult]:
    return [MethodResult.load(p) for p in sorted(directory.glob("*.json"))]


def results_table(results: list[MethodResult]) -> pd.DataFrame:
    """Bảng tổng hợp, sắp theo nhóm rồi theo macro-F1 giảm dần."""
    df = pd.DataFrame([r.summary() for r in results])
    df["family_order"] = df["Nhóm"].map({f: i for i, f in enumerate(FAMILIES)})
    df = df.sort_values(["family_order", "macro_f1"], ascending=[True, False])
    return df.drop(columns="family_order").reset_index(drop=True)


def bootstrap_accuracy_ci(
    y_true: list[str], y_pred: list[str], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Khoảng tin cậy 95% của accuracy bằng bootstrap trên các câu test."""
    correct = np.asarray(y_true) == np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[samples].mean(axis=1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def mcnemar_pvalue(y_true: list[str], pred_a: list[str], pred_b: list[str]) -> float:
    """Kiểm định McNemar (chính xác, 2 phía): 2 mô hình có tỉ lệ đúng khác nhau thật không?"""
    from scipy.stats import binomtest

    truth = np.asarray(y_true)
    a_right, b_right = np.asarray(pred_a) == truth, np.asarray(pred_b) == truth
    only_a, only_b = int(np.sum(a_right & ~b_right)), int(np.sum(~a_right & b_right))
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def summary_markdown(table: pd.DataFrame) -> str:
    """Bảng markdown gọn từ :func:`results_table` (dùng cho README / báo cáo)."""
    lines = [
        "| # | Nhóm | Phương pháp | Accuracy | Macro-F1 | Huấn luyện | Suy luận (ms/câu) "
        "| Tham số học |",
        "|---|---|---|---|---|---|---|---|",
    ]
    ranked = table.sort_values("accuracy", ascending=False).reset_index(drop=True)
    for i, row in ranked.iterrows():
        train = "—" if pd.isna(row["train_time_s"]) else _format_seconds(row["train_time_s"])
        infer = "—" if pd.isna(row["infer_ms_per_q"]) else f"{row['infer_ms_per_q']:.2f}"
        trainable = "0 (zero-shot)" if not row["uses_train_data"] else _format_count(
            row["n_trainable_params"])
        lines.append(
            f"| {i + 1} | {row['Nhóm']} | {row['Phương pháp']} | {row['accuracy']:.3f} "
            f"| {row['macro_f1']:.3f} | {train} | {infer} | {trainable} |"
        )
    return "\n".join(lines)


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 120 else f"{seconds / 60:.1f} phút"


def _format_count(n) -> str:
    if n is None or pd.isna(n):
        return "—"
    n = int(n)
    if n == 0:
        return "0"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.0f}K"
    return str(n)
