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

Chống vượt hạn mức của server (xem :class:`UsageLimiter`):

- giới hạn số request đồng thời, số request/phút và số token/phút phía client;
- trần token cho cả lượt chạy (ngân sách), kiểm tra *trước* khi gửi từng request;
- gặp lỗi hết hạn mức / sai key (HTTP 401, 402, 403, 429 sau khi đã thử lại) hoặc nhiều lỗi liên
  tiếp thì dừng cả lượt chạy: các câu còn lại không được gửi, ``classify_many`` báo
  :class:`RunAborted` để kết quả thiếu không bị lưu nhầm;
- cache câu trả lời theo nội dung request (``cache_path``) để chạy lại notebook không tốn thêm.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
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
    cached: bool = False
    cost_usd: float | None = None  # chi phí server báo về (nếu có), ví dụ header của LiteLLM


# --------------------------------------------------------------------------------------
# Chống vượt hạn mức
# --------------------------------------------------------------------------------------
class QuotaError(RuntimeError):
    """Lượt chạy sắp vượt trần token tự đặt (:attr:`UsageLimiter.max_total_tokens`)."""


class RunAborted(RuntimeError):
    """``classify_many`` đã dừng giữa chừng; ``predictions`` là kết quả (thiếu) tới lúc dừng."""

    def __init__(self, reason: str, predictions: list[APIPrediction]):
        super().__init__(f"Đã dừng lượt chạy: {reason}")
        self.reason = reason
        self.predictions = predictions


@dataclass
class UsageLimiter:
    """Giới hạn phía client, dùng chung được cho nhiều classifier gọi cùng một server.

    - ``max_concurrency``: số request đồng thời tối đa (số luồng của ``classify_many``).
    - ``requests_per_minute`` / ``tokens_per_minute``: cửa sổ trượt 60 giây. Token của request
      chưa gửi được ước lượng dư (:meth:`APIClassifier.estimate_tokens`).
    - ``max_total_tokens``: trần token (vào + ra) cho cả lượt chạy. Request nào có thể làm vượt
      trần thì không được gửi, và lượt chạy dừng lại.
    - ``max_consecutive_errors``: nhiều lỗi liên tiếp (server hỏng, mất mạng...) thì dừng.

    Khi đã dừng (:attr:`stop_reason` khác ``None``), mọi classifier dùng chung limiter này
    không gửi thêm request nào.
    """

    max_concurrency: int = 4
    requests_per_minute: int = 200
    tokens_per_minute: int = 200_000
    max_total_tokens: int | None = None
    max_consecutive_errors: int = 10
    window_s: float = 60.0
    total_tokens: int = field(default=0, init=False)
    n_requests: int = field(default=0, init=False)
    stop_reason: str | None = field(default=None, init=False)

    def __post_init__(self):
        self._lock = threading.Lock()
        self._window: deque[tuple[float, int]] = deque()  # (thời điểm gửi, token ước lượng)
        self._reserved = 0  # token ước lượng của các request đang chờ trả lời
        self._consecutive_errors = 0

    def acquire(self, est_tokens: int) -> None:
        """Chờ tới khi được gửi 1 request; báo :class:`QuotaError` nếu có thể vượt ngân sách."""
        est_tokens = min(est_tokens, self.tokens_per_minute)
        while True:
            with self._lock:
                if self.stop_reason:
                    raise QuotaError(self.stop_reason)
                if (self.max_total_tokens is not None and
                        self.total_tokens + self._reserved + est_tokens > self.max_total_tokens):
                    raise QuotaError(f"sắp vượt trần {self.max_total_tokens:,} token "
                                     f"(đã dùng {self.total_tokens:,})")
                now = time.monotonic()
                while self._window and now - self._window[0][0] >= self.window_s:
                    self._window.popleft()
                used = sum(t for _, t in self._window)
                if (len(self._window) < self.requests_per_minute
                        and used + est_tokens <= self.tokens_per_minute):
                    self._window.append((now, est_tokens))
                    self._reserved += est_tokens
                    self.n_requests += 1
                    return
                wait = self.window_s - (now - self._window[0][0])
            time.sleep(min(max(wait, 0.05), 1.0))

    def release(self, est_tokens: int, actual_tokens: int | None, ok: bool) -> None:
        """Ghi nhận token thật (thiếu số liệu thì tính theo ước lượng) và đếm lỗi liên tiếp."""
        est_tokens = min(est_tokens, self.tokens_per_minute)
        with self._lock:
            self._reserved -= est_tokens
            self.total_tokens += est_tokens if actual_tokens is None else actual_tokens
            self._consecutive_errors = 0 if ok else self._consecutive_errors + 1
            if self._consecutive_errors >= self.max_consecutive_errors and not self.stop_reason:
                self.stop_reason = f"{self._consecutive_errors} lỗi liên tiếp"

    def stop(self, reason: str) -> None:
        with self._lock:
            self.stop_reason = self.stop_reason or reason


def fatal_error_reason(exc: Exception) -> str | None:
    """Lỗi nào phải dừng cả lượt chạy (thay vì chỉ tính câu đó là sai)?"""
    if isinstance(exc, QuotaError):
        return str(exc)
    status = getattr(exc, "status_code", None)  # lỗi HTTP của SDK openai / anthropic
    if status is None:  # requests.HTTPError
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return f"HTTP {status}: key không hợp lệ hoặc không có quyền"
    if status in (402, 429):
        return f"HTTP {status}: hết hạn mức hoặc vượt tốc độ (SDK đã thử lại)"
    if status == 400 and any(w in str(exc).lower() for w in ("budget", "quota")):
        return "HTTP 400: hết ngân sách"
    return None


_FILE_LOCK = threading.Lock()


def _append_jsonl(path: Path, record: dict) -> None:
    with _FILE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class APIClassifier:
    """Giao diện chung: ``classify`` 1 câu, ``classify_many`` nhiều câu song song."""

    name = "api"
    env_key: str = ""
    max_output_tokens: int = 0

    def __init__(self, log_path: Path | None = None, cache_path: Path | None = None,
                 limiter: UsageLimiter | None = None):
        self.log_path = log_path
        self.cache_path = cache_path
        self.limiter = limiter or UsageLimiter()
        self._cache: dict[str, dict] = {}
        if cache_path is not None and Path(cache_path).exists():
            for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self._cache[record["key"]] = record["prediction"]

    @classmethod
    def has_credentials(cls) -> bool:
        return bool(os.environ.get(cls.env_key))

    def request_preview(self, question: str) -> dict:
        """Nội dung request sẽ gửi đi (để xem prompt mà không cần gọi API)."""
        raise NotImplementedError

    def _call(self, question: str) -> APIPrediction:
        raise NotImplementedError

    def cache_key(self, question: str) -> str:
        body = json.dumps(self.request_preview(question), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(f"{type(self).__name__}|{body}".encode()).hexdigest()

    def estimate_tokens(self, question: str) -> int:
        """Ước lượng dư số token của 1 request: ~3 ký tự/token cho phần gửi đi + phần trả lời."""
        sent = json.dumps(self.request_preview(question), ensure_ascii=False)
        return len(sent) // 3 + self.max_output_tokens

    def classify(self, question: str) -> APIPrediction:
        key = self.cache_key(question)
        if key in self._cache:
            return APIPrediction(**{**self._cache[key], "cached": True})

        t0 = time.perf_counter()
        est = self.estimate_tokens(question)
        acquired = False
        try:
            self.limiter.acquire(est)
            acquired = True
            pred = self._call(question)
        except Exception as exc:  # 1 câu lỗi không làm hỏng cả lượt chạy...
            pred = APIPrediction(label=None, error=f"{type(exc).__name__}: {exc}")
            reason = fatal_error_reason(exc)
            if reason:  # ...trừ lỗi hết hạn mức / sai key: dừng hẳn
                self.limiter.stop(reason)
        pred.latency_s = round(time.perf_counter() - t0, 3)
        if pred.label not in LABELS and pred.error is None:
            pred.error = f"Nhãn không hợp lệ: {pred.label!r}"
        if acquired:
            actual = None
            if pred.input_tokens is not None:
                actual = pred.input_tokens + (pred.output_tokens or 0)
            self.limiter.release(est, actual, ok=pred.error is None)
            self._log(question, pred)
            if pred.error is None and self.cache_path is not None:
                self._cache[key] = asdict(pred)
                _append_jsonl(Path(self.cache_path), {"key": key, "prediction": asdict(pred)})
        return pred

    def classify_many(self, questions: list[str], workers: int | None = None) -> list[APIPrediction]:
        """Gọi song song nhiều request (giữ đúng thứ tự câu hỏi).

        Số luồng không vượt ``limiter.max_concurrency``. Nếu lượt chạy bị dừng (hết hạn mức,
        vượt ngân sách, nhiều lỗi liên tiếp...), báo :class:`RunAborted`.
        """
        from tqdm.auto import tqdm

        workers = min(workers or self.limiter.max_concurrency, self.limiter.max_concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            preds = list(tqdm(pool.map(self.classify, questions), total=len(questions),
                              desc=self.name))
        if self.limiter.stop_reason:
            raise RunAborted(self.limiter.stop_reason, preds)
        return preds

    def _log(self, question: str, pred: APIPrediction) -> None:
        if self.log_path is not None:
            record = {"time": datetime.now().isoformat(timespec="seconds"),
                      "classifier": self.name, "question": question, **asdict(pred)}
            _append_jsonl(Path(self.log_path), record)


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
        cache_path: Path | None = None,
        limiter: UsageLimiter | None = None,
    ):
        super().__init__(log_path, cache_path, limiter)
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL)
        self.few_shot = few_shot
        self.effort = effort
        self.max_tokens = self.max_output_tokens = max_tokens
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
    ``OPENAI_MODEL``. Đầu ra ép theo JSON schema (``response_format``), ``temperature=0``,
    ``max_tokens`` nhỏ để chặn câu trả lời dài bất thường.

    Request **không** có field ``user``: một số server (ví dụ server của Khoa CNTT) áp hạn mức
    khác, thấp hơn, khi field này chứa email.
    """

    env_key = "OPENAI_API_KEY"
    COST_HEADER = "x-litellm-response-cost"  # server dùng LiteLLM (như server của Khoa) báo chi phí

    def __init__(
        self,
        model: str | None = None,
        few_shot: pd.DataFrame | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 50,
        max_retries: int = 3,
        client=None,
        log_path: Path | None = None,
        cache_path: Path | None = None,
        limiter: UsageLimiter | None = None,
    ):
        super().__init__(log_path, cache_path, limiter)
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.few_shot = few_shot
        self.max_output_tokens = max_tokens
        self.max_retries = max_retries
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.api_key = api_key
        self._client = client
        self.name = f"openai:{self.model}:{'few' if few_shot is not None else 'zero'}-shot"

    def request_preview(self, question: str) -> dict:
        return {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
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
                api_key=self.api_key or os.environ.get("OPENAI_API_KEY"), base_url=self.base_url,
                max_retries=self.max_retries,  # thử lại có chờ với lỗi 429 / 5xx tạm thời
            )
        return self._client

    def _call(self, question: str) -> APIPrediction:
        raw = self.client.chat.completions.with_raw_response.create(**self.request_preview(question))
        response = raw.parse()
        choice = response.choices[0]
        text = choice.message.content or ""
        cost = raw.headers.get(self.COST_HEADER)
        usage = {"input_tokens": getattr(response.usage, "prompt_tokens", None),
                 "output_tokens": getattr(response.usage, "completion_tokens", None),
                 "cost_usd": float(cost) if cost else None}
        if choice.finish_reason == "length":
            return APIPrediction(label=None, raw=text, error="finish_reason=length", **usage)
        return APIPrediction(label=json.loads(text)["label"], raw=text, **usage)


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
        cache_path: Path | None = None,
        limiter: UsageLimiter | None = None,
    ):
        super().__init__(log_path, cache_path, limiter)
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
    """Đóng gói kết quả. Thời gian suy luận = tổng độ trễ của từng request (như gọi tuần tự),
    nên không phụ thuộc số luồng hay việc lấy lại câu trả lời từ cache."""
    proba = None
    if all(p.proba for p in preds):
        proba = [[round(p.proba.get(label, 0.0), 4) for label in LABELS] for p in preds]
    n_errors = sum(p.error is not None for p in preds)
    tokens_in = sum(p.input_tokens or 0 for p in preds)
    tokens_out = sum(p.output_tokens or 0 for p in preds)
    latency = sum(p.latency_s or 0.0 for p in preds)
    costs = [p.cost_usd for p in preds if p.cost_usd is not None]
    return MethodResult(
        method_id=method_id,
        name=name,
        family=FAMILY_API,
        texts=splits.test["text"].tolist(),
        y_true=splits.test["label"].tolist(),
        y_pred=[p.label or "INVALID" for p in preds],
        proba=proba,
        infer_time_s=round(latency, 2),
        uses_train_data=uses_train_data,
        notes="Thời gian suy luận = độ trễ trung bình mỗi request qua mạng (gọi tuần tự).",
        params={**params, "n_errors": n_errors, "n_cached": sum(p.cached for p in preds),
                "input_tokens": tokens_in, "output_tokens": tokens_out,
                "cost_usd": round(sum(costs), 4) if costs else None,
                "wall_time_s": round(wall_time_s, 2)},
    )
