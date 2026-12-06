"""Settings loaded from the environment / .env. Never log or print secret values."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from dotenv import dotenv_values


class ConfigError(RuntimeError):
    """A required setting is missing. The message names variables, never values."""


def _environment() -> dict[str, str]:
    """Values from .env, overridden by real environment variables."""
    values = {k: v for k, v in dotenv_values(".env").items() if v is not None}
    values.update(os.environ)
    return values


def _require(env: Mapping[str, str], names: tuple[str, ...]) -> dict[str, str]:
    missing = [n for n in names if not env.get(n)]
    if missing:
        raise ConfigError(
            f"Missing required setting(s): {', '.join(missing)}. "
            "Add them to .env (see .env.example)."
        )
    return {n: env[n] for n in names}


@dataclass(frozen=True)
class EndpointSettings:
    base_url: str
    api_key: str = field(repr=False)  # repr=False keeps the key out of logs and tracebacks


@dataclass(frozen=True)
class JudgeSettings:
    base_url: str
    api_key: str = field(repr=False)
    large_model: str = ""
    small_model: str = ""
    embed_model: str = ""


def judge_settings(env: Mapping[str, str] | None = None) -> JudgeSettings:
    values = _require(env if env is not None else _environment(),
                      ("LEHMUS_BASE_URL", "LEHMUS_API_KEY", "JUDGE_LARGE_MODEL", "JUDGE_SMALL_MODEL",
                       "JUDGE_EMBED_MODEL"))
    return JudgeSettings(base_url=values["LEHMUS_BASE_URL"], api_key=values["LEHMUS_API_KEY"],
                         large_model=values["JUDGE_LARGE_MODEL"], small_model=values["JUDGE_SMALL_MODEL"],
                         embed_model=values["JUDGE_EMBED_MODEL"])


def endpoint_settings(env: Mapping[str, str] | None = None) -> EndpointSettings:
    values = _require(env if env is not None else _environment(),
                      ("ENDPOINT_BASE_URL", "ENDPOINT_API_KEY"))
    return EndpointSettings(base_url=values["ENDPOINT_BASE_URL"].rstrip("/"),
                            api_key=values["ENDPOINT_API_KEY"])
