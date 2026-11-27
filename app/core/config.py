"""Minimal stdlib-only runtime configuration for SteinerMart Text-to-SQL engine and harness."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key.upper()] = val
    return values


def _env_lookup(file_env: dict[str, str], name: str, default: str) -> str:
    key = name.upper()
    if key in os.environ:
        return os.environ[key]
    if key in file_env:
        return file_env[key]
    return default


def _env_int(file_env: dict[str, str], name: str, default: int) -> int:
    raw = _env_lookup(file_env, name, "")
    if not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(file_env: dict[str, str], name: str, default: float) -> float:
    raw = _env_lookup(file_env, name, "")
    if not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class Settings:
    app_name: str = "steiner-mart-sql"
    app_env: str = "research"
    log_level: str = "INFO"

    # OpenAI-compatible LLM runtime
    maf_provider: str = "openai"
    maf_run_timeout_seconds: int = 60
    agent_api_key: str = ""
    agent_base_url: str = "http://localhost:4000/v1"
    agent_model: str = "qwen-max"
    agent_briefing_model: str = "qwen-chat"
    agent_linear_model: str = "qwen-plus"
    agent_orchestration_model: str = "qwen-plus"
    agent_deepseek_model: str = "deepseek-flash"
    agent_gemini_model: str = "gemini-3.8-flash"
    mart_agent_model: str = "qwen-max"
    cross_backbone_models: str = (
        "qwen-max,qwen-plus,qwen-chat,deepseek-flash,gemini-3.8-flash"
    )

    briefing_timeout_seconds: float = 20.0
    llm_temperature: float = 0.3
    llm_temperature_workflow: float = 0.3
    llm_temperature_briefing: float = 0.5
    agent_pool_size: int = 100

    # Local LiteLLM gateway defaults
    litellm_proxy_base_url: str = "http://localhost:4000/v1"
    litellm_proxy_api_key: str = "sk-litellm-master-key"
    litellm_default_model: str = "qwen-max"

    # Slice metadata defaults (sanitized placeholders; local DuckDB used in research)
    obs_bucket: str = "fmcg-ai"
    obs_endpoint: str = "obs.fmcg.example.com"

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        path = env_file or (Path(".env") if Path(".env").is_file() else _REPO_ROOT / ".env")
        fe = _parse_env_file(path)
        pool_size = _env_int(fe, "agent_pool_size", 100)
        if pool_size <= 0:
            pool_size = 100
        return cls(
            app_name=_env_lookup(fe, "app_name", "steiner-mart-sql"),
            app_env=_env_lookup(fe, "app_env", "research"),
            log_level=_env_lookup(fe, "log_level", "INFO"),
            maf_provider=_env_lookup(fe, "maf_provider", "openai"),
            maf_run_timeout_seconds=_env_int(fe, "maf_run_timeout_seconds", 60),
            agent_api_key=_env_lookup(fe, "agent_api_key", ""),
            agent_base_url=_env_lookup(fe, "agent_base_url", "http://localhost:4000/v1"),
            agent_model=_env_lookup(fe, "agent_model", "qwen-max"),
            agent_briefing_model=_env_lookup(fe, "agent_briefing_model", "qwen-chat"),
            agent_linear_model=_env_lookup(fe, "agent_linear_model", "qwen-plus"),
            agent_orchestration_model=_env_lookup(fe, "agent_orchestration_model", "qwen-plus"),
            agent_deepseek_model=_env_lookup(fe, "agent_deepseek_model", "deepseek-flash"),
            agent_gemini_model=_env_lookup(fe, "agent_gemini_model", "gemini-3.8-flash"),
            mart_agent_model=_env_lookup(fe, "mart_agent_model", "qwen-max"),
            cross_backbone_models=_env_lookup(
                fe,
                "cross_backbone_models",
                "qwen-max,qwen-plus,qwen-chat,deepseek-flash,gemini-3.8-flash",
            ),
            briefing_timeout_seconds=_env_float(fe, "briefing_timeout_seconds", 20.0),
            llm_temperature=_env_float(fe, "llm_temperature", 0.3),
            llm_temperature_workflow=_env_float(fe, "llm_temperature_workflow", 0.3),
            llm_temperature_briefing=_env_float(fe, "llm_temperature_briefing", 0.5),
            agent_pool_size=pool_size,
            litellm_proxy_base_url=_env_lookup(
                fe, "litellm_proxy_base_url", "http://localhost:4000/v1"
            ),
            litellm_proxy_api_key=_env_lookup(
                fe, "litellm_proxy_api_key", "sk-litellm-master-key"
            ),
            litellm_default_model=_env_lookup(fe, "litellm_default_model", "qwen-max"),
            obs_bucket=_env_lookup(fe, "obs_bucket", "fmcg-ai"),
            obs_endpoint=_env_lookup(fe, "obs_endpoint", "obs.fmcg.example.com"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
