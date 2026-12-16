"""Kiểm thử 3 client API với một server HTTP giả lập chạy local (không cần API key thật).

Server giả lập ghi lại request nhận được và trả về response đúng định dạng của từng API,
nhờ đó kiểm tra được: request gửi đi đúng cấu trúc (system prompt, few-shot, JSON schema...)
và client đọc đúng nhãn từ response.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import openai
import pandas as pd
import pytest

from textclf.config import LABELS
from textclf.llm_api import (
    ClaudeClassifier,
    OpenAICompatibleClassifier,
    RunAborted,
    TypeSafeDecisionClassifier,
    UsageLimiter,
    predictions_table,
)
from textclf.prompts import LABEL_SCHEMA, SYSTEM_PROMPT

ANSWER = "HUM"


class FakeAPIHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    error_status: int | None = None  # đặt giá trị để giả lập server từ chối (429, 401...)

    def log_message(self, *args):  # tắt log của http.server
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeAPIHandler.requests.append({"path": self.path, "headers": dict(self.headers),
                                        "body": body})
        if FakeAPIHandler.error_status is not None:
            data = json.dumps({"error": {"message": "Budget has been exceeded",
                                         "type": "budget_exceeded"}}).encode()
            self.send_response(FakeAPIHandler.error_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path.startswith("/v1/messages"):
            payload = {
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": body["model"], "stop_reason": "end_turn", "stop_sequence": None,
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig"},
                    {"type": "text", "text": json.dumps({"label": ANSWER})},
                ],
                "usage": {"input_tokens": 321, "output_tokens": 7},
            }
        elif self.path.endswith("/chat/completions"):
            payload = {
                "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant",
                                         "content": json.dumps({"label": ANSWER})}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 6, "total_tokens": 306},
            }
        elif self.path == "/v1/systemone":
            probs = {label: 0.01 for label in LABELS} | {ANSWER: 0.95}
            payload = {"model": body["model"], "usage": {},
                       "answers": {"answer_type": {"choice": ANSWER, "confidence": 0.95,
                                                   "probabilities": probs}}}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(payload).encode()
        self.send_response(200)
        if self.path.endswith("/chat/completions"):
            self.send_header("x-litellm-response-cost", "0.000125")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def server():
    FakeAPIHandler.requests = []
    FakeAPIHandler.error_status = None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPIHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture()
def few_shot():
    return pd.DataFrame({"text": ["Who wrote Hamlet ?", "Where is Rome ?"],
                         "label": ["HUM", "LOC"]})


@pytest.mark.parametrize("use_fallbacks", [True, False])
def test_claude_request_and_parse(server, few_shot, use_fallbacks):
    client = anthropic.Anthropic(api_key="test-key", base_url=server, max_retries=0)
    clf = ClaudeClassifier(few_shot=few_shot, client=client, use_fallbacks=use_fallbacks)
    pred = clf.classify("Who invented the telephone ?")

    assert pred.error is None and pred.label == ANSWER
    assert (pred.input_tokens, pred.output_tokens) == (321, 7)
    req = FakeAPIHandler.requests[-1]
    body = req["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == SYSTEM_PROMPT
    assert body["output_config"] == {"effort": "low",
                                     "format": {"type": "json_schema", "schema": LABEL_SCHEMA}}
    # 2 ví dụ few-shot (user + assistant) rồi câu hỏi cần phân loại
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"] * 2 + ["user"]
    assert body["messages"][1]["content"] == '{"label": "HUM"}'
    assert body["messages"][-1]["content"] == "Who invented the telephone ?"
    if use_fallbacks:
        assert body["fallbacks"] == "default"
        assert ClaudeClassifier.FALLBACK_BETA in req["headers"].get("anthropic-beta", "")
    else:
        assert "fallbacks" not in body


def test_openai_compatible_request_and_parse(server):
    client = openai.OpenAI(api_key="test-key", base_url=f"{server}/v1", max_retries=0)
    clf = OpenAICompatibleClassifier(model="qwen-test", client=client)
    pred = clf.classify("Who invented the telephone ?")

    assert pred.error is None and pred.label == ANSWER
    assert pred.cost_usd == pytest.approx(0.000125)  # chi phí đọc từ header của server
    body = FakeAPIHandler.requests[-1]["body"]
    assert body["model"] == "qwen-test" and body["temperature"] == 0
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert body["response_format"]["json_schema"]["schema"] == LABEL_SCHEMA
    assert body["max_tokens"] == 50  # chặn câu trả lời dài bất thường
    # Không gửi field `user`: server của Khoa áp trần ngân sách thấp hơn nếu field này có email.
    assert "user" not in body


def openai_classifier(server, **kwargs):
    client = openai.OpenAI(api_key="test-key", base_url=f"{server}/v1", max_retries=0)
    return OpenAICompatibleClassifier(model="qwen-test", client=client, **kwargs)


QUESTIONS = [f"Who is person number {i} ?" for i in range(6)]


def test_token_budget_stops_run_before_exceeding(server):
    limiter = UsageLimiter(max_concurrency=1)
    clf = openai_classifier(server, limiter=limiter)
    est = clf.estimate_tokens(QUESTIONS[0])
    limiter.max_total_tokens = 2 * est + 10  # server tính 306 token/request -> chỉ đủ cho 2 request

    with pytest.raises(RunAborted) as info:
        clf.classify_many(QUESTIONS)
    assert len(FakeAPIHandler.requests) == 2
    assert limiter.total_tokens <= limiter.max_total_tokens
    preds = info.value.predictions
    assert [p.label for p in preds[:2]] == [ANSWER, ANSWER]
    assert all(p.label is None and "QuotaError" in p.error for p in preds[2:])


@pytest.mark.parametrize("status", [429, 401, 402, 403])
def test_quota_or_auth_error_stops_whole_run(server, status):
    FakeAPIHandler.error_status = status
    clf = openai_classifier(server, limiter=UsageLimiter(max_concurrency=1))
    with pytest.raises(RunAborted) as info:
        clf.classify_many(QUESTIONS)
    assert len(FakeAPIHandler.requests) == 1  # dừng ngay sau lần bị từ chối đầu tiên
    assert f"HTTP {status}" in info.value.reason


def test_shared_limiter_stops_other_classifiers(server, few_shot):
    limiter = UsageLimiter(max_concurrency=1)
    FakeAPIHandler.error_status = 429
    with pytest.raises(RunAborted):
        openai_classifier(server, limiter=limiter).classify_many(QUESTIONS[:2])
    with pytest.raises(RunAborted):
        openai_classifier(server, few_shot=few_shot, limiter=limiter).classify_many(QUESTIONS[:2])
    assert len(FakeAPIHandler.requests) == 1


def test_many_consecutive_errors_stop_run():
    client = openai.OpenAI(api_key="x", base_url="http://127.0.0.1:9/v1", max_retries=0)
    clf = OpenAICompatibleClassifier(client=client,
                                     limiter=UsageLimiter(max_concurrency=1, max_consecutive_errors=3))
    with pytest.raises(RunAborted, match="3 lỗi liên tiếp"):
        clf.classify_many(QUESTIONS)
    assert clf.limiter.n_requests == 3


def test_cache_avoids_paying_twice(server, tmp_path):
    cache = tmp_path / "cache.jsonl"
    first = openai_classifier(server, cache_path=cache).classify(QUESTIONS[0])
    again = openai_classifier(server, cache_path=cache).classify(QUESTIONS[0])
    assert len(FakeAPIHandler.requests) == 1
    assert not first.cached and again.cached and again.label == ANSWER


def test_requests_per_minute_limit_waits(server):
    limiter = UsageLimiter(max_concurrency=2, requests_per_minute=2, window_s=0.5)
    t0 = time.perf_counter()
    preds = openai_classifier(server, limiter=limiter).classify_many(QUESTIONS[:4])
    assert all(p.label == ANSWER for p in preds)
    assert time.perf_counter() - t0 >= 0.5  # request thứ 3, 4 phải chờ cửa sổ kế tiếp


def test_typesafe_request_and_parse(server):
    clf = TypeSafeDecisionClassifier(api_url=server, api_key="test-key")
    pred = clf.classify("Who invented the telephone ?")

    assert pred.error is None and pred.label == ANSWER
    assert pred.proba[ANSWER] == pytest.approx(0.95)
    req = FakeAPIHandler.requests[-1]
    assert req["headers"]["Authorization"] == "Bearer test-key"
    criteria = req["body"]["questions"]["answer_type"]["criteria"]
    assert list(criteria) == LABELS


def test_errors_are_recorded_not_raised(few_shot):
    # Không có server nào ở cổng 9 -> lỗi kết nối được ghi lại, không làm dừng chương trình.
    client = anthropic.Anthropic(api_key="x", base_url="http://127.0.0.1:9", max_retries=0)
    preds = ClaudeClassifier(client=client).classify_many(["Who ?", "Where ?"], workers=2)
    assert all(p.label is None and p.error for p in preds)
    table = predictions_table(["Who ?", "Where ?"], preds, gold=["HUM", "LOC"])
    assert not table["correct"].any()
