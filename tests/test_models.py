from pathlib import Path

import pytest
from google.genai import types

from keel.models import Settings, build_chat_model


def _settings(**overrides) -> Settings:
    defaults = dict(
        google_api_key="fake-google-key",
        gemini_model="gemini-helium",
        gemini_fallback_model="gemini-3.5-flash-lite",
        openrouter_api_key="fake-or-key",
        openrouter_model="meta-llama/llama-3.3-70b-instruct:free",
        local_llm_base_url="http://127.0.0.1:9931/v1",
        local_llm_model="Qwen3.5-4B-abliterated-Q4_K_M",
        local_llm_disable_thinking=True,
        hf_token="",
        hf_username="",
        agent_code_url="https://github.com/moazzamaliakamonad-byte/keel",
        scoring_api_base="https://agents-course-unit4-scoring.hf.space",
        data_dir=Path("data"),
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_gemini_and_fallback_with_thinking_level():
    llm = build_chat_model(_settings(), provider="gemini", thinking_level="high")
    assert llm.model == "gemini-helium"
    assert llm.max_retries == 1
    assert llm.thinking_config["thinking_level"] == types.ThinkingLevel.HIGH

    fb = build_chat_model(
        _settings(), provider="gemini_fallback", thinking_level="minimal"
    )
    assert fb.model == "gemini-3.5-flash-lite"
    assert fb.thinking_config["thinking_level"] == types.ThinkingLevel.MINIMAL


def test_openrouter_and_local_config():
    or_llm = build_chat_model(_settings(), provider="openrouter")
    assert or_llm.openai_api_base == "https://openrouter.ai/api/v1"
    assert or_llm.model_name == "meta-llama/llama-3.3-70b-instruct:free"
    assert or_llm.max_retries == 1

    local_llm = build_chat_model(_settings(), provider="local")
    assert local_llm.openai_api_base == "http://127.0.0.1:9931/v1"
    assert local_llm.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_validation_guards():
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_chat_model(_settings(google_api_key=""), provider="gemini")

    with pytest.raises(ValueError, match="thinking_level"):
        build_chat_model(_settings(), provider="gemini", thinking_level="turbo")

    with pytest.raises(ValueError, match="Unknown provider"):
        build_chat_model(_settings(), provider="bedrock")