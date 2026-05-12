from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class ApiConfig(BaseModel):
    endpoint: HttpUrl
    api_token: str = Field(min_length=1)


class ModelProfileConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    max_tokens: int = Field(default=100, ge=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0, le=1)


class AppConfig(BaseModel):
    api: ApiConfig
    default_model: str = Field(min_length=1)
    models: dict[str, ModelProfileConfig]

    @model_validator(mode="after")
    def validate_default_model(self) -> "AppConfig":
        if self.default_model not in self.models:
            raise ValueError(
                f"default_model '{self.default_model}' is not defined in models"
            )
        return self


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    config_path = Path(path)
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw_config)


def get_model_profile(
    config: AppConfig,
    model_alias: str | None = None,
) -> ModelProfileConfig:
    selected_alias = model_alias or config.default_model
    try:
        return config.models[selected_alias]
    except KeyError as exc:
        available = ", ".join(sorted(config.models))
        raise RuntimeError(
            f"Unknown model alias '{selected_alias}'. Available models: {available}"
        ) from exc


def build_payload(config: ModelProfileConfig, prompt: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": config.max_tokens,
    }
    if config.temperature is not None:
        payload["temperature"] = config.temperature
    if config.top_p is not None:
        payload["top_p"] = config.top_p

    extra_values = config.model_extra or {}
    payload.update(extra_values)
    return payload
