from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every value can be set in .env or in the environment."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    extractor: Literal["claude", "baseline", "ollama"] = Field("baseline", alias="DOCFLOW_EXTRACTOR")
    inbox: Path = Field(Path("inbox"), alias="DOCFLOW_INBOX")
    var: Path = Field(Path("var"), alias="DOCFLOW_VAR")  # state, logs, xlsx
    models: Path = Field(Path("models"), alias="DOCFLOW_MODELS")
    workers: int = Field(4, ge=1, le=16, alias="DOCFLOW_WORKERS")
    max_attempts: int = Field(3, ge=1, alias="DOCFLOW_MAX_ATTEMPTS")
    min_ocr_confidence: float = Field(0.80, alias="DOCFLOW_MIN_OCR_CONFIDENCE")

    anthropic_api_key: SecretStr | None = Field(None, alias="ANTHROPIC_API_KEY")
    claude_model: str = Field("claude-opus-5-6", alias="CLAUDE_MODEL")
    claude_effort: Literal["low", "medium", "high"] = Field("low", alias="CLAUDE_EFFORT")

    ollama_url: str = Field("http://127.0.0.1:11434", alias="OLLAMA_URL")
    ollama_model: str = Field("qwen3.5:4b-q4_K_M", alias="OLLAMA_MODEL")

    google_sheet_id: str | None = Field(None, alias="GOOGLE_SHEET_ID")
    google_credentials: Path = Field(Path("secrets/google.json"), alias="GOOGLE_CREDENTIALS_FILE")
    telegram_token: SecretStr | None = Field(None, alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(None, alias="TELEGRAM_CHAT_ID")


@lru_cache
def get_settings() -> Settings:
    return Settings()
