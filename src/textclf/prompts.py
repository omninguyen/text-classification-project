"""Prompt dùng chung cho mọi LLM (API và mô hình mở chạy local).

Dùng chung một system prompt và cùng bộ ví dụ few-shot giúp so sánh công bằng giữa
LLM qua API và LLM mở chạy local.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import pandas as pd

from .config import LABEL_DESCRIPTIONS, LABELS

SYSTEM_PROMPT = (
    "You are a question classifier for the TREC question classification task.\n"
    "Classify the user's question by the type of answer it expects, "
    "using exactly one of these labels:\n"
    + "\n".join(f"- {label}: {LABEL_DESCRIPTIONS[label]}" for label in LABELS)
    + "\nAnswer with the label only."
)


# JSON schema cho structured output: câu trả lời chỉ có thể là 1 trong 6 nhãn.
LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
    "additionalProperties": False,
}


def label_as_text(label: str) -> str:
    return label


def label_as_json(label: str) -> str:
    return json.dumps({"label": label})


def build_turns(
    question: str,
    few_shot: pd.DataFrame | None = None,
    format_answer: Callable[[str], str] = label_as_text,
) -> list[dict[str, str]]:
    """Các lượt hội thoại user/assistant (không gồm system prompt).

    Ví dụ few-shot được đưa vào dưới dạng các cặp (user: câu hỏi, assistant: nhãn),
    sau đó là câu hỏi cần phân loại. ``format_answer`` quyết định câu trả lời mẫu là nhãn
    trơn (LLM local) hay JSON ``{"label": ...}`` (API dùng structured output).
    """
    turns: list[dict[str, str]] = []
    if few_shot is not None:
        for text, label in zip(few_shot["text"], few_shot["label"]):
            turns.append({"role": "user", "content": text})
            turns.append({"role": "assistant", "content": format_answer(label)})
    turns.append({"role": "user", "content": question})
    return turns


def parse_label(text: str) -> str | None:
    """Lấy nhãn từ câu trả lời dạng văn bản tự do (dự phòng khi không có structured output)."""
    upper = text.strip().upper()
    for label in LABELS:
        if upper.startswith(label):
            return label
    found = [label for label in LABELS if label in upper]
    return found[0] if len(found) == 1 else None
