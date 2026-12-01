"""Amazon Bedrock（Converse API）を、OpenAI の chat.completions.create と同じ形で呼ぶアダプター。

ViolationDetector は `client.chat.completions.create(model=..., messages=..., response_format=...)` と
`resp.choices[0].message.content`・`resp.usage` だけを使う。このアダプターを渡すと、判定の流れと
プロンプトを変えずに、呼び出し先だけを Bedrock（Amazon Nova など）に替えられる。

- Converse API には OpenAI の json_schema（strict）に当たる指定がない。プロンプト側で「JSON だけを出力する」と
  指示し、応答から JSON オブジェクトを取り出して返す（Nova は ```json で囲んで返すことがある）。
  投稿本文を引用した JSON などを答えと取り違えないよう、response_format の schema の required のキーを
  すべて持つオブジェクトだけを候補にし、複数あれば最後のもの（最終回答）を選ぶ。
- enum の制約（decision が warn/safe か、条文 ID が候補にあるか）は呼び出し側（ViolationDetector）で検証する。
- 判定の再現性のため temperature は 0 にする。出力が上限で切れたとき（stopReason=max_tokens）は警告を出す。
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 1024
READ_TIMEOUT_SECONDS = 10
CONNECT_TIMEOUT_SECONDS = 3
MAX_ATTEMPTS = 3

_BEDROCK_MODEL_PREFIXES = ("amazon.", "us.amazon.", "eu.amazon.", "apac.amazon.")


def is_bedrock_model(model_id: Optional[str]) -> bool:
    """Bedrock のモデル ID（例: us.amazon.nova-lite-v1:0）かどうか"""
    return (model_id or "").strip().lower().startswith(_BEDROCK_MODEL_PREFIXES)


def should_use_bedrock(model: Optional[str]) -> bool:
    """判定に Bedrock を使うか。DETECTION_MODE=bedrock、または auto（未設定）で Bedrock のモデル ID のとき True"""
    mode = (os.environ.get("DETECTION_MODE") or "").strip().lower()
    return mode == "bedrock" or (mode in ("", "auto") and is_bedrock_model(model))


def _required_keys(response_format: Optional[dict]) -> list[str]:
    try:
        return list(response_format["json_schema"]["schema"].get("required", []))
    except (KeyError, TypeError, AttributeError):
        return []


def extract_json_text(text: str, required_keys: Optional[list[str]] = None) -> str:
    """応答の文字列から JSON オブジェクトを取り出す。

    required_keys をすべて持つオブジェクトのうち、最後のものを返す（指定がなければ最後のオブジェクト）。
    見つからなければ元の文字列を返す（呼び出し側の json.loads が失敗し、判定エラーとして扱われる）。
    """
    s = (text or "").strip()
    decoder = json.JSONDecoder()
    found = None
    i = s.find("{")
    while i >= 0:
        try:
            obj, end = decoder.raw_decode(s[i:])
        except json.JSONDecodeError:
            i = s.find("{", i + 1)
            continue
        if isinstance(obj, dict) and all(k in obj for k in (required_keys or [])):
            found = obj
        i = s.find("{", i + end)
    return json.dumps(found, ensure_ascii=False) if found is not None else s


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
        if resp.get("stopReason") == "max_tokens":
            logger.warning("Bedrock response was truncated by maxTokens=%s (model=%s)", self._max_tokens, model)
        parts = resp.get("output", {}).get("message", {}).get("content", []) or []
        text = "".join(p.get("text", "") for p in parts)
        if response_format:
            text = extract_json_text(text, _required_keys(response_format))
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
            from botocore.config import Config

            region = region or os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
            # Lambda のタイムアウト（30 秒）の中で、判定と条文の選択の 2 回を呼べるように短めにする。
            # スロットリングは adaptive の再試行で待つ
            cfg = Config(read_timeout=READ_TIMEOUT_SECONDS, connect_timeout=CONNECT_TIMEOUT_SECONDS,
                         retries={"max_attempts": MAX_ATTEMPTS, "mode": "adaptive"})
            runtime = boto3.client("bedrock-runtime", region_name=region, config=cfg)
        self.api_key = None  # Decisions API（OpenAI 専用）は使わない
        self.chat = _Chat(_Completions(runtime, max_tokens, temperature))
