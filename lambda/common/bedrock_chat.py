"""Amazon Bedrock（Converse API）を、OpenAI の chat.completions.create と同じ形で呼ぶアダプター。

ViolationDetector は `client.chat.completions.create(model=..., messages=..., response_format=...)` と
`resp.choices[0].message.content`・`resp.usage` だけを使う。このアダプターを渡すと、判定の流れと
プロンプトを変えずに、呼び出し先だけを Bedrock（Amazon Nova など）に替えられる。

- Converse API には OpenAI の json_schema（strict）に当たる指定がないため、response_format は使わない。
  プロンプト側で「JSON だけを出力する」と指示しており、応答から最初の JSON オブジェクトを取り出して返す
  （Nova は ```json で囲んで返すことがある）。enum の制約は呼び出し側（ViolationDetector）で検証している。
- 判定の再現性のため temperature は 0 にする。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_MAX_TOKENS = 512

_BEDROCK_MODEL_PREFIXES = ("amazon.", "us.amazon.", "eu.amazon.", "apac.amazon.", "global.amazon.")


def is_bedrock_model(model_id: Optional[str]) -> bool:
    """Bedrock のモデル ID（例: us.amazon.nova-lite-v1:0）かどうか"""
    return (model_id or "").strip().lower().startswith(_BEDROCK_MODEL_PREFIXES)


def should_use_bedrock(model: Optional[str]) -> bool:
    """判定に Bedrock を使うか。DETECTION_MODE=bedrock、または auto（未設定）で Bedrock のモデル ID のとき True"""
    mode = (os.environ.get("DETECTION_MODE") or "").strip().lower()
    return mode == "bedrock" or (mode in ("", "auto") and is_bedrock_model(model))


def extract_json_text(text: str) -> str:
    """応答の文字列から、最初の JSON オブジェクトの部分を取り出す。見つからなければ元の文字列を返す。"""
    s = (text or "").strip()
    start = s.find("{")
    if start < 0:
        return s
    try:
        obj, _end = json.JSONDecoder().raw_decode(s[start:])
        return json.dumps(obj, ensure_ascii=False)
    except json.JSONDecodeError:
        end = s.rfind("}")
        return s[start : end + 1] if end > start else s


@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    prompt_tokens_details: Any = None


@dataclass
class _Response:
    choices: list
    usage: _Usage


def _to_converse_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    system: list[dict] = []
    conv: list[dict] = []
    for m in messages:
        role = m.get("role")
        text = m.get("content") or ""
        if role == "system":
            system.append({"text": text})
        else:
            conv.append({"role": "assistant" if role == "assistant" else "user", "content": [{"text": text}]})
    return system, conv


class _Completions:
    def __init__(self, runtime, max_tokens: int, temperature: float):
        self._runtime = runtime
        self._max_tokens = max_tokens
        self._temperature = temperature

    def create(self, model: str, messages: list[dict], response_format: Optional[dict] = None, **_kw) -> _Response:
        system, conv = _to_converse_messages(messages)
        req: dict = {
            "modelId": model,
            "messages": conv,
            "inferenceConfig": {"maxTokens": self._max_tokens, "temperature": self._temperature},
        }
        if system:
            req["system"] = system
        resp = self._runtime.converse(**req)
        parts = resp.get("output", {}).get("message", {}).get("content", []) or []
        text = "".join(p.get("text", "") for p in parts)
        if response_format:
            text = extract_json_text(text)
        usage = resp.get("usage", {}) or {}
        return _Response(
            choices=[_Choice(message=_Message(content=text))],
            usage=_Usage(prompt_tokens=usage.get("inputTokens", 0), completion_tokens=usage.get("outputTokens", 0)),
        )


class _Chat:
    def __init__(self, completions: _Completions):
        self.completions = completions


class BedrockChatClient:
    """openai.OpenAI の代わりに ViolationDetector へ渡すクライアント。"""

    def __init__(self, runtime=None, region: Optional[str] = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.0):
        if runtime is None:
            import boto3

            region = region or os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
            runtime = boto3.client("bedrock-runtime", region_name=region)
        self.api_key = None  # Decisions API（OpenAI 専用）は使わない
        self.chat = _Chat(_Completions(runtime, max_tokens, temperature))
