"""Bedrock（Converse API）で判定する経路のテスト。実際の Bedrock は呼ばず、偽の runtime で応答を返す。"""
import json

import pytest

from common.bedrock_chat import BedrockChatClient, extract_json_text, is_bedrock_model, should_use_bedrock
from app_inspect.services.violation_detector import ViolationDetector

NOVA_LITE = "us.amazon.nova-lite-v1:0"


class FakeRuntime:
    """bedrock-runtime の converse だけを持つ偽物。responses を順に返し、受け取った引数を記録する"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []

    def converse(self, **kw):
        self.requests.append(kw)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": item}]}},
            "usage": {"inputTokens": 100, "outputTokens": 20},
        }


# --- extract_json_text ---

def test_extract_json_text_strips_code_fence():
    text = '```json\n{"decision": "warn", "candidates": ["11-xiii"], "reason": "勧誘"}\n```'
    assert json.loads(extract_json_text(text)) == {"decision": "warn", "candidates": ["11-xiii"], "reason": "勧誘"}


def test_extract_json_text_ignores_text_around_json():
    text = '判定結果です。{"article_id": "11-xiii", "reason": "x"} 以上です。'
    assert json.loads(extract_json_text(text))["article_id"] == "11-xiii"


def test_extract_json_text_returns_input_when_no_json():
    assert extract_json_text("no json here") == "no json here"


# --- モデル ID と切り替え ---

@pytest.mark.parametrize("model,expected", [
    (NOVA_LITE, True),
    ("amazon.nova-micro-v1:0", True),
    ("gpt-6-luna", False),
    ("gpt-4o-mini", False),
    (None, False),
])
def test_is_bedrock_model(model, expected):
    assert is_bedrock_model(model) is expected


def test_should_use_bedrock_by_mode_and_model(monkeypatch):
    monkeypatch.delenv("DETECTION_MODE", raising=False)
    assert should_use_bedrock(NOVA_LITE) is True
    assert should_use_bedrock("gpt-6-luna") is False
    monkeypatch.setenv("DETECTION_MODE", "bedrock")
    assert should_use_bedrock("gpt-6-luna") is True
    monkeypatch.setenv("DETECTION_MODE", "decisions")
    assert should_use_bedrock(NOVA_LITE) is False


def test_auto_mode_resolves_to_bedrock_for_bedrock_model(monkeypatch):
    monkeypatch.delenv("DETECTION_MODE", raising=False)
    det = ViolationDetector(openai_client=None, judge_model=NOVA_LITE)
    assert det.detection_mode == "bedrock"


# --- アダプター ---

def test_client_maps_messages_and_usage():
    rt = FakeRuntime(['{"article_id": "11-xiii", "reason": "r"}'])
    client = BedrockChatClient(runtime=rt)
    resp = client.chat.completions.create(
        model=NOVA_LITE,
        messages=[{"role": "user", "content": "hello"}],
        response_format={"type": "json_schema"},
    )
    req = rt.requests[0]
    assert req["modelId"] == NOVA_LITE
    assert req["messages"] == [{"role": "user", "content": [{"text": "hello"}]}]
    assert req["inferenceConfig"]["temperature"] == 0.0
    assert json.loads(resp.choices[0].message.content)["article_id"] == "11-xiii"
    assert resp.usage.prompt_tokens == 100 and resp.usage.completion_tokens == 20


# --- 判定（経路 B を Bedrock で） ---

def test_bedrock_mode_warn_picks_article():
    rt = FakeRuntime([
        '```json\n{"decision": "warn", "candidates": ["11-xiii", "11-xvi"], "reason": "外部グループへの勧誘"}\n```',
        '{"article_id": "11-xiii", "reason": "WhatsApp グループへの招待"}',
    ])
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=rt), judge_model=NOVA_LITE,
                            detection_mode="bedrock")
    res = det.detect("WhatsApp グループを作りました https://chat.whatsapp.com/EXAMPLE")
    assert res.is_violation is True
    assert res.method == "Bedrock"
    assert res.article_id == "11-xiii"
    assert len(rt.requests) == 2  # 判定と条文の選択


def test_bedrock_mode_safe_does_not_choose_article():
    rt = FakeRuntime(['{"decision": "safe", "candidates": ["11-xvi"], "reason": "技術の質問"}'])
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=rt), judge_model=NOVA_LITE,
                            detection_mode="bedrock")
    res = det.detect("Transformer の注意機構について質問です")
    assert res.is_violation is False
    assert res.article_id is None
    assert len(rt.requests) == 1


def test_bedrock_mode_api_error_is_reported_as_detection_error():
    rt = FakeRuntime([RuntimeError("ThrottlingException")])
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=rt), judge_model=NOVA_LITE,
                            detection_mode="bedrock")
    res = det.detect("hello")
    # 現状の仕様（ISS-01）: 判定の失敗は「違反なし」＋理由が「LLM判定エラー」で始まる
    assert res.is_violation is False
    assert res.reason.startswith("LLM判定エラー")
