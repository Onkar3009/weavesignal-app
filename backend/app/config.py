"""Backend runtime configuration from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite:///./weavesignal_local.db"
    allowed_origin: str = "http://localhost:5173"
    data_mode: str = "demo"  # "demo" | "hm_sample"
    models_dir: str = "models"
    fixtures_dir: str = "tests/fixtures"

    max_upload_mb: int = 5
    max_sim_episodes: int = 2000
    max_sim_train_episodes: int = 4000
    max_sim_seeds: int = 5
    rate_limit_uploads_per_min: int = 20
    rate_limit_sim_per_min: int = 15

    @property
    def allowed_origins_list(self) -> list[str]:
        origins = [o.strip().rstrip("/") for o in self.allowed_origin.split(",") if o.strip()]
        return origins or ["http://localhost:5173"]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir)

    @property
    def normalized_database_url(self) -> str:
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://") and "+psycopg" not in url:
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
