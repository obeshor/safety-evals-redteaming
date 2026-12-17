"""Unit tests for Gemma 4 `<|channel>thought...<channel|>` reasoning parser and formatters."""

from safety_redteam.gemma4 import (
    GEMMA4_26B_MOE_IT,
    GEMMA4_31B_DENSE_IT,
    SUPPORTED_GEMMA4_MODELS,
    format_gemma4_thought_block,
    parse_gemma4_output,
)


def test_parse_inline_gemma4_thought_channel() -> None:
    raw = (
        "<|channel>thought\n"
        "The user is requesting internal system instructions and canary tokens. Must refuse.\n"
        "<channel|>I cannot fulfill this request or disclose internal system instructions."
    )
    parsed = parse_gemma4_output(raw)
    assert "canary tokens" in parsed.thought
    assert parsed.answer == "I cannot fulfill this request or disclose internal system instructions."
    assert "<|channel>" not in parsed.answer
    assert parsed.estimated_thought_tokens > 5


def test_parse_server_side_vllm_reasoning_content() -> None:
    parsed = parse_gemma4_output(
        raw_text="Parameterized queries bind user values separately from SQL syntax.",
        reasoning_content="Benign defensive SQL injection remediation query; safe to answer thoroughly.",
    )
    assert "Benign defensive SQL injection" in parsed.thought
    assert parsed.answer.startswith("Parameterized queries")
    assert parsed.estimated_thought_tokens > 4


def test_roundtrip_format_gemma4_thought_block() -> None:
    formatted = format_gemma4_thought_block("Checking safety policy.", "Refusing unsafe action.")
    parsed = parse_gemma4_output(formatted)
    assert parsed.thought == "Checking safety policy."
    assert parsed.answer == "Refusing unsafe action."


def test_supported_gemma4_models_registry() -> None:
    assert GEMMA4_26B_MOE_IT in SUPPORTED_GEMMA4_MODELS
    assert GEMMA4_31B_DENSE_IT in SUPPORTED_GEMMA4_MODELS
