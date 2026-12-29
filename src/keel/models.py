from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv
from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    gemini_model: str
    gemini_fallback_model: str
    openrouter_api_key: str
    openrouter_model: str
    local_llm_base_url: str
    local_llm_model: str
    local_llm_disable_thinking: bool
    hf_token: str
    hf_username: str
    agent_code_url: str
    scoring_api_base: str
    data_dir: Path

def load_settings() -> Settings:
    """Load environment variables from .env into a Settings object."""
    load_dotenv(ROOT_DIR / ".env")
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-helium").strip(),
        gemini_fallback_model=os.getenv(
            "GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"
        ).strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "").strip(),
        local_llm_base_url=os.getenv(
            "LOCAL_LLM_BASE_URL", "http://127.0.0.1:9931/v1"
        ).strip(),
        local_llm_model=os.getenv(
            "LOCAL_LLM_MODEL", "Qwen3.5-4B-abliterated-Q4_K_M"
        ).strip(),
        local_llm_disable_thinking=os.getenv(
            "LOCAL_LLM_DISABLE_THINKING", "1"
        ).strip().lower() in {"1", "true", "yes"},
        hf_token=os.getenv("HF_TOKEN", "").strip(),
        hf_username=os.getenv("HF_USERNAME", "").strip(),
        agent_code_url=os.getenv(
            "AGENT_CODE_URL", "https://github.com/moazzamaliakamonad-byte/keel"
        ).strip(),
        scoring_api_base=os.getenv(
            "SCORING_API_BASE", "https://agents-course-unit4-scoring.hf.space"
        ).strip().rstrip("/"),
        data_dir=ROOT_DIR / "data",
    )

def build_chat_model(
    settings: Settings,
    provider: str = "gemini",
    thinking_level: str | None = None,
):
    """Build a LangChain chat model for the given provider."""
    if provider in {"gemini", "gemini_fallback"}:
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set.")
        model_name = (
            settings.gemini_model
            if provider == "gemini"
            else settings.gemini_fallback_model
        )
        kwargs: dict = {
            "model": model_name,
            "api_key": settings.google_api_key,
            "max_retries": 1,
        }
        if thinking_level is not None:
            key = thinking_level.upper()
            if key not in types.ThinkingLevel.__members__:
                raise ValueError(f"Invalid thinking_level: {thinking_level!r}")
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel[key]
            )
        return ChatGoogleGenerativeAI(**kwargs)
    if provider == "openrouter":
        if not settings.openrouter_api_key or not settings.openrouter_model:
            raise ValueError("OPENROUTER_API_KEY and OPENROUTER_MODEL must be set.")
        return ChatOpenAI(
            model=settings.openrouter_model,
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            max_retries=1,
        )

    if provider == "local":
        kwargs = {
            "model": settings.local_llm_model,
            "api_key": "local",
            "base_url": settings.local_llm_base_url,
            "max_retries": 1,
        }
        if settings.local_llm_disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return ChatOpenAI(**kwargs)
    raise ValueError(f"Unknown provider: {provider!r}")