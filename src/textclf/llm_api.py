"""(2) Phân loại văn bản bằng API của LLM và Decision model.

Không cần huấn luyện: mô tả bài toán trong prompt (zero-shot), có thể kèm vài ví dụ
(few-shot), rồi gửi từng câu hỏi lên API. Ba loại client có chung giao diện
:class:`APIClassifier`:

- :class:`ClaudeClassifier` — Anthropic Messages API (Claude), đầu ra ép theo JSON schema
  (structured output) nên nhãn luôn hợp lệ.
- :class:`OpenAICompatibleClassifier` — mọi server tương thích OpenAI Chat Completions
  (OpenAI, vLLM, Ollama, server Qwen nội bộ...).
- :class:`TypeSafeDecisionClassifier` — *decision model* ``jev`` của TypeSafe: không sinh văn
  bản, mà chọn 1 trong các tiêu chí (``choice``) và trả về xác suất cho từng nhãn.

API key được đọc từ biến môi trường (hoặc file ``.env``), không bao giờ ghi vào code/log.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import LABEL_DESCRIPTIONS, LABELS
from .evaluation import FAMILY_API, MethodResult
from .prompts import LABEL_SCHEMA, SYSTEM_PROMPT, build_turns, label_as_json

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_TYPESAFE_MODEL = "jev-latest"
DEFAULT_TYPESAFE_URL = "https://api.typesafe.ai"


@dataclass
class APIPrediction:
    """Kết quả 1 lần gọi API."""

    label: str | None
    proba: dict[str, float] | None = None
    raw: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    error: str | None = None


class APIClassifier:
    """Giao diện chung: ``classify`` 1 câu, ``classify_many`` nhiều câu song song."""

    name = "api"
    env_key: str = ""

    def __init__(self, log_path: Path | None = None):
        self.log_path = log_path
        self._log_lock = threading.Lock()

    @classmethod
    def has_credentials(cls) -> bool:
        return bool(os.environ.get(cls.env_key))

    def request_preview(self, question: str) -> dict:
        """Nội dung request sẽ gửi đi (để xem prompt mà không cần gọi API)."""
        raise NotImplementedError

    def _call(self, question: str) -> APIPrediction:
        raise NotImplementedError

    def classify(self, question: str) -> APIPrediction:
        t0 = time.perf_counter()
        try:
            pred = self._call(question)
        except Exception as exc:  # 1 câu lỗi không làm hỏng cả lượt chạy
            pred = APIPrediction(label=None, error=f"{type(exc).__name__}: {exc}")
        pred.latency_s = round(time.perf_counter() - t0, 3)
        if pred.label not in LABELS and pred.error is None:
            pred.error = f"Nhãn không hợp lệ: {pred.label!r}"
        self._log(question, pred)
        return pred

    def classify_many(self, questions: list[str], workers: int = 8) -> list[APIPrediction]:
        """Gọi song song nhiều request (giữ đúng thứ tự câu hỏi)."""
        from tqdm.auto import tqdm

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(tqdm(pool.map(self.classify, questions), total=len(questions),
                             desc=self.name))

    def _log(self, question: str, pred: APIPrediction) -> None:
        if self.log_path is None:
            return
        record = {"time": datetime.now().isoformat(timespec="seconds"), "classifier": self.name,
                  "question": question, **asdict(pred)}
        with self._log_lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# Claude (Anthropic Messages API)
# --------------------------------------------------------------------------------------
class ClaudeClassifier(APIClassifier):
    """Phân loại bằng Claude qua Anthropic Messages API.

    - ``output_config.format``: JSON schema chỉ cho phép ``{"label": <1 trong 6 nhãn>}``.
    - ``output_config.effort = "low"``: phân loại câu ngắn không cần suy luận dài.
    - ``fallbacks="default"`` (beta): nếu model từ chối vì lý do an toàn, API tự chạy lại
      trên model dự phòng trong cùng request. Tắt bằng ``use_fallbacks=False``.
    """

    env_key = "ANTHROPIC_API_KEY"
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(
        self,
        model: str | None = None,
        few_shot: pd.DataFrame | None = None,
        effort: str = "low",
        max_tokens: int = 1024,
        use_fallbacks: bool = True,
        client=None,
        log_path: Path | None = None,
    ):
        super().__init__(log_path)
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL)
        self.few_shot = few_shot
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks
        self._client = client
        self.name = f"claude:{self.model}:{'few' if few_shot is not None else 'zero'}-shot"

    def request_preview(self, question: str) -> dict:
        params = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": build_turns(question, self.few_shot, label_as_json),
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": LABEL_SCHEMA},
            },
        }
        if self.use_fallbacks:
            params.update(betas=[self.FALLBACK_BETA], fallbacks="default")
        return params

    @property
    def client(self):
        if self._client is None:  # chỉ tạo client (và cần key) khi thật sự gọi API
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _call(self, question: str) -> APIPrediction:
        params = self.request_preview(question)
        if self.use_fallbacks:
            response = self.client.beta.messages.create(**params)
        else:
            response = self.client.messages.create(**params)
        usage = {"input_tokens": response.usage.input_tokens,
                 "output_tokens": response.usage.output_tokens}
        if response.stop_reason in ("refusal", "max_tokens"):
            return APIPrediction(label=None, error=f"stop_reason={response.stop_reason}", **usage)
        text = next((b.text for b in response.content if b.type == "text"), "")
        return APIPrediction(label=json.loads(text)["label"], raw=text, **usage)


# --------------------------------------------------------------------------------------
# Server tương thích OpenAI Chat Completions
# --------------------------------------------------------------------------------------
class OpenAICompatibleClassifier(APIClassifier):
    """Phân loại bằng mọi server tương thích OpenAI (OpenAI, vLLM, Ollama, server Qwen...).

    Cấu hình qua tham số hoặc biến môi trường ``OPENAI_API_KEY``, ``OPENAI_BASE_URL``,
    ``OPENAI_MODEL``. Đầu ra ép theo JSON schema (``response_format``), ``temperature=0``.
    """

    env_key = "OPENAI_API_KEY"

    def __init__(
        self,
        model: str | None = None,
        few_shot: pd.DataFrame | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        client=None,
        log_path: Path | None = None,
    ):
        super().__init__(log_path)
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.few_shot = few_shot
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.api_key = api_key
        self._client = client
        self.name = f"openai:{self.model}:{'few' if few_shot is not None else 'zero'}-shot"

    def request_preview(self, question: str) -> dict:
        return {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         *build_turns(question, self.few_shot, label_as_json)],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "question_class", "strict": True, "schema": LABEL_SCHEMA},
            },
        }

    @property
    def client(self):
        if self._client is None:
            import openai

            self._client = openai.OpenAI(
                api_key=self.api_key or os.environ.get("OPENAI_API_KEY"), base_url=self.base_url
            )
        return self._client

    def _call(self, question: str) -> APIPrediction:
        response = self.client.chat.completions.create(**self.request_preview(question))
        text = response.choices[0].message.content or ""
        usage = response.usage
        return APIPrediction(
            label=json.loads(text)["label"], raw=text,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )


# --------------------------------------------------------------------------------------
# Decision model TypeSafe (jev)
# --------------------------------------------------------------------------------------
class TypeSafeDecisionClassifier(APIClassifier):
    """Decision model ``jev`` của TypeSafe (endpoint ``POST /v1/systemone``).

    Không có prompt văn bản: request gồm ``state`` (câu hỏi) và ``questions`` (các quyết định
    cần đưa ra). Ta dùng 1 quyết định loại ``choice`` với 6 tiêu chí = 6 nhãn; API trả về
    nhãn được chọn, độ tự tin và xác suất của từng nhãn.
    """

    env_key = "TYPESAFE_API_KEY"
    QUESTIONS = {
        "answer_type": {
            "type": "choice",
            "instructions": "What type of answer does this question expect?",
            "criteria": {label: desc[0].upper() + desc[1:] for label, desc in
                         LABEL_DESCRIPTIONS.items()},
        }
    }

    def __init__(
        self,
        model: str | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60,
        session=None,
        log_path: Path | None = None,
    ):
        super().__init__(log_path)
        import requests

        self.model = model or os.environ.get("TYPESAFE_MODEL", DEFAULT_TYPESAFE_MODEL)
        self.api_url = (api_url or os.environ.get("TYPESAFE_API_URL", DEFAULT_TYPESAFE_URL)).rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        self.session.headers["Authorization"] = f"Bearer {key}"
        self.name = f"typesafe:{self.model}"

    def request_preview(self, question: str) -> dict:
        return {"model": self.model, "state": {"question": question}, "questions": self.QUESTIONS}

    def _call(self, question: str) -> APIPrediction:
        response = self.session.post(f"{self.api_url}/v1/systemone",
                                     json=self.request_preview(question), timeout=self.timeout)
        response.raise_for_status()
        answer = response.json()["answers"]["answer_type"]
        return APIPrediction(label=answer["choice"], proba=answer.get("probabilities"),
                             raw=json.dumps(answer))


# --------------------------------------------------------------------------------------
# Chuyển kết quả về định dạng so sánh chung
# --------------------------------------------------------------------------------------
def predictions_table(questions: list[str], preds: list[APIPrediction],
                      gold: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame([asdict(p) for p in preds])
    df.insert(0, "question", questions)
    if gold is not None:
        df.insert(1, "gold", gold)
        df["correct"] = df["gold"] == df["label"]
    return df


def to_method_result(
    method_id: str,
    name: str,
    splits,
    preds: list[APIPrediction],
    wall_time_s: float,
    params: dict,
    uses_train_data: bool,
) -> MethodResult:
    proba = None
    if all(p.proba for p in preds):
        proba = [[round(p.proba.get(label, 0.0), 4) for label in LABELS] for p in preds]
    n_errors = sum(p.error is not None for p in preds)
    tokens_in = sum(p.input_tokens or 0 for p in preds)
    tokens_out = sum(p.output_tokens or 0 for p in preds)
    return MethodResult(
        method_id=method_id,
        name=name,
        family=FAMILY_API,
        texts=splits.test["text"].tolist(),
        y_true=splits.test["label"].tolist(),
        y_pred=[p.label or "INVALID" for p in preds],
        proba=proba,
        infer_time_s=round(wall_time_s, 2),
        uses_train_data=uses_train_data,
        notes="Thời gian suy luận = thời gian thực khi gọi song song (phụ thuộc mạng, server).",
        params={**params, "n_errors": n_errors, "input_tokens": tokens_in,
                "output_tokens": tokens_out},
    )
