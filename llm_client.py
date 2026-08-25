"""Small OpenAI Responses API adapter for the context A/B experiment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).parent
DEFAULT_MODEL = "gpt-5.6-sol"
INSTRUCTIONS = """你是一位協助使用者回答問題的 AI 助手。
請依照輸入中實際提供的 context 回答，不要假裝知道未提供的個人資訊。
回答請清楚、自然且精簡。"""


@dataclass(frozen=True)
class LLMResult:
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int


def validate_api_key(api_key: str) -> None:
    if not api_key:
        raise RuntimeError(
            "找不到 OPENAI_API_KEY。請複製 .env.example 為 .env，"
            "並在本機填入 API key。"
        )

    if not api_key.isascii():
        raise RuntimeError(
            "OPENAI_API_KEY 含有非 ASCII 字元。請確認 .env 中填入的是實際的 "
            "API key，而不是「你的 API key」等提示文字。"
        )


def load_settings() -> str:
    # This demo treats the project-local .env as the source of truth. Without
    # override=True, an old value exported in the terminal would silently win.
    load_dotenv(ROOT / ".env", override=True)
    validate_api_key(os.getenv("OPENAI_API_KEY", ""))
    return os.getenv("OPENAI_MODEL", DEFAULT_MODEL)


def baseline_context(question: str) -> str:
    return f"[Current Question]\n{question}"


def generate_answer(
    context: str,
    model: str | None = None,
    client: Any | None = None,
) -> LLMResult:
    configured_model = load_settings()
    api_client = client or OpenAI()
    response = api_client.responses.create(
        model=model or configured_model,
        instructions=INSTRUCTIONS,
        input=context,
        reasoning={"effort": "none"},
        max_output_tokens=600,
        store=False,
    )
    usage = response.usage
    return LLMResult(
        answer=response.output_text,
        model=response.model,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
    )


def print_llm_result(label: str, result: LLMResult) -> None:
    print(f"\n=== LLM Answer: {label} ===")
    print(f"model: {result.model}")
    print(
        "usage: "
        f"input={result.input_tokens}, "
        f"output={result.output_tokens}, "
        f"total={result.total_tokens}"
    )
    print(result.answer)
