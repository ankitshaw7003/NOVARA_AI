
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    APP_NAME: str = "NOVARA_AI"
    APP_VERSION: str = "0.1.0"

    AI_PROVIDER: Literal["local", "cloud", "hybrid"] = "hybrid"

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b"

    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = ""

    DATABASE_PATH: str = "data/novara.db"

    MEMORY_LIMIT: int = Field(default=10, ge=1, le=100)

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("OLLAMA_BASE_URL")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:

        value = value.strip().rstrip("/")

        if not value.startswith(("http://", "https://")):
            raise ValueError("Invalid Ollama URL")

        return value

    @property
    def database_file(self) -> Path:

        path = Path(self.DATABASE_PATH)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        return path


settings = Settings()

