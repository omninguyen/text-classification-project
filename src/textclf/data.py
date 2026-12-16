"""Đọc bộ dữ liệu TREC Question Classification (Li & Roth, 2002).

Mỗi dòng của file gốc có dạng ``NHÃN_THÔ:nhãn_mịn câu hỏi``, ví dụ::

    DESC:manner How did serfdom develop in and then leave Russia ?

Ta dùng nhãn thô (6 lớp). Tập train gốc (5.452 câu) được chia stratified thành
train/validation (90/10) để chọn siêu tham số; tập test chuẩn TREC_10 (500 câu) chỉ
dùng để đánh giá cuối cùng.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, LABELS, SEED, VAL_SIZE

TRAIN_FILE = "train_5500.label"
TEST_FILE = "TREC_10.label"
SOURCE_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"


@dataclass(frozen=True)
class TrecSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        """Số câu theo nhãn ở từng tập."""
        counts = {
            name: df["label"].value_counts().reindex(LABELS, fill_value=0)
            for name, df in [("train", self.train), ("val", self.val), ("test", self.test)]
        }
        table = pd.DataFrame(counts)
        table.loc["Tổng"] = table.sum()
        return table


def download_trec(data_dir: Path = DATA_DIR) -> None:
    """Tải 2 file gốc từ trang của nhóm CogComp nếu chưa có."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in (TRAIN_FILE, TEST_FILE):
        path = data_dir / name
        if not path.exists():
            urllib.request.urlretrieve(SOURCE_URL + name, path)


def read_trec(path: Path) -> pd.DataFrame:
    """Đọc 1 file TREC thành DataFrame với các cột ``text``, ``label``, ``fine_label``."""
    rows = []
    with open(path, "rb") as f:
        for line in f:
            # File train có đúng 1 byte lỗi (0xF0 trong "sister city") -> thay bằng khoảng trắng.
            label, _, text = line.replace(b"\xf0", b" ").strip().decode("ascii").partition(" ")
            coarse, _, fine = label.partition(":")
            rows.append({"text": text, "label": coarse, "fine_label": fine})
    df = pd.DataFrame(rows)
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Nhãn lạ trong {path}: {unknown}")
    return df


def load_trec(
    data_dir: Path = DATA_DIR, val_size: float = VAL_SIZE, seed: int = SEED
) -> TrecSplits:
    """Trả về 3 tập train / val / test (val tách stratified từ train gốc)."""
    if not (data_dir / TRAIN_FILE).exists() or not (data_dir / TEST_FILE).exists():
        download_trec(data_dir)
    full_train = read_trec(data_dir / TRAIN_FILE)
    test = read_trec(data_dir / TEST_FILE)
    train, val = train_test_split(
        full_train, test_size=val_size, stratify=full_train["label"], random_state=seed
    )
    return TrecSplits(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def sample_few_shot(train: pd.DataFrame, k_per_label: int = 3, seed: int = SEED) -> pd.DataFrame:
    """Lấy ngẫu nhiên ``k`` câu mỗi nhãn từ tập train (dùng làm ví dụ few-shot)."""
    parts = [
        train[train["label"] == label].sample(n=k_per_label, random_state=seed)
        for label in LABELS
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
