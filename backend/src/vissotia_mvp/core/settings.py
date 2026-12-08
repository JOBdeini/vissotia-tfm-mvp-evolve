from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]
    valuation_pilot_enabled: bool = False
    valuation_catboost_enabled: bool = False
    valuation_catboost_artifact: Path = (
        REPOSITORY_ROOT / "models/artifacts/vissotia_catboost_ajuste_local_piloto_v2.joblib"
    )
    valuation_catboost_sha256: str = (
        "85e860a4449060557d3bd4acd68cc1ea91d4d2dc7552324fde7147c58e3013bb"
    )
    valuation_model_registry: Path = REPOSITORY_ROOT / "models" / "registry.json"
    valuation_model_artifact: Path = (
        REPOSITORY_ROOT / "models" / "artifacts" / "modelo_valoracion_inicial_xgboost.joblib"
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
