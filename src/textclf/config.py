"""Cấu hình dùng chung: đường dẫn, nhãn, seed."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TEXTCLF_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data" / "trec"
RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

SEED = 42
VAL_SIZE = 0.1

# 6 nhãn thô (coarse) của TREC, theo thứ tự cố định để mọi phương pháp dùng chung.
LABELS: list[str] = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: label for label, i in LABEL2ID.items()}

# Mô tả nhãn: dùng cho prompt LLM, decision model và báo cáo.
LABEL_DESCRIPTIONS: dict[str, str] = {
    "ABBR": "an abbreviation, or the expansion/meaning of an abbreviation "
    "(e.g. 'What does NASA stand for?')",
    "DESC": "a description, definition, manner or reason "
    "(e.g. 'What is a virus?', 'Why is the sky blue?', 'How do bees make honey?')",
    "ENTY": "an entity such as an animal, body part, color, creative work, currency, "
    "disease, event, food, instrument, language, letter, plant, product, religion, sport, "
    "substance, symbol, technique, term, vehicle, word or other thing",
    "HUM": "a person, group of people, organization, title or description of a person "
    "(e.g. 'Who invented the telephone?')",
    "LOC": "a location such as a city, country, mountain, state or other place "
    "(e.g. 'Where is the Eiffel Tower?')",
    "NUM": "a numeric value such as a code, count, date, distance, money, order, "
    "percentage, period, size, speed, temperature or weight",
}

# Cụm từ ngắn gọn cho từng nhãn (dùng cho NLI zero-shot).
LABEL_VERBALIZERS: dict[str, str] = {
    "ABBR": "an abbreviation or what an abbreviation stands for",
    "DESC": "a description, definition, explanation or reason",
    "ENTY": "a thing, object, animal, product, term or other entity",
    "HUM": "a person, group of people or organization",
    "LOC": "a location or place",
    "NUM": "a number, date, quantity, amount or measurement",
}

# Câu hỏi mẫu dùng để thử nhanh mọi mô hình ở cuối mỗi notebook.
DEMO_QUESTIONS: list[str] = [
    "Who is Newton ?",
    "How many students are in the class ?",
    "Where is Hanoi ?",
    "What does NASA stand for ?",
    "Why is the sky blue ?",
    "What is the best programming language ?",
    "When is the Tet holiday ?",
]
