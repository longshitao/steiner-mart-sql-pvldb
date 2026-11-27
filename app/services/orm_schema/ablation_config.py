"""Runtime non-destructive ablation configuration for SteinerMart experiments.

All flags default to False so the production / main evaluation path is 100% unchanged
unless explicitly enabled via `ablation_scope(...)` or `STEINERMART_ABLATION`.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Iterable, Iterator

VALID_ABLATION_FLAGS: frozenset[str] = frozenset(
    {
        "no_dir_weights",
        "no_role_tag",
        "no_fanout_warn",
        "no_neg_strip",
        "flat_bm25",
        "no_vector",
        "no_pre_gates",
        "no_grain_gate",
        "no_tier3_preprocess",
        "no_preprocess",
    }
)


@dataclass(frozen=True)
class AblationConfig:
    no_dir_weights: bool = False
    no_role_tag: bool = False
    no_fanout_warn: bool = False
    no_neg_strip: bool = False
    flat_bm25: bool = False
    no_vector: bool = False
    no_pre_gates: bool = False
    no_grain_gate: bool = False
    no_tier3_preprocess: bool = False
    no_preprocess: bool = False

    @classmethod
    def from_flags(cls, flags: Iterable[str] | str | None) -> "AblationConfig":
        if not flags:
            return cls()
        if isinstance(flags, str):
            parts = [x.strip() for x in flags.split(",") if x.strip()]
        else:
            parts = [str(x).strip() for x in flags if str(x).strip()]
        unknown = [p for p in parts if p not in VALID_ABLATION_FLAGS]
        if unknown:
            raise ValueError(
                f"Unknown ablation flag(s): {unknown}. Valid: {sorted(VALID_ABLATION_FLAGS)}"
            )
        kwargs = {p: True for p in parts}
        return cls(**kwargs)

    def active_flags(self) -> tuple[str, ...]:
        return tuple(k for k, v in asdict(self).items() if v)

    def any_active(self) -> bool:
        return bool(self.active_flags())


_DEFAULT_CFG = AblationConfig()
_CURRENT_ABLATION: ContextVar[AblationConfig | None] = ContextVar(
    "steinermart_ablation_cfg", default=None
)


def parse_ablation_flags(raw: str | None) -> tuple[str, ...]:
    return AblationConfig.from_flags(raw).active_flags()


def get_ablation_config() -> AblationConfig:
    cfg = _CURRENT_ABLATION.get()
    if cfg is not None:
        return cfg
    env_raw = (os.environ.get("STEINERMART_ABLATION") or "").strip()
    if env_raw:
        return AblationConfig.from_flags(env_raw)
    return _DEFAULT_CFG


@contextmanager
def ablation_scope(flags: Iterable[str] | str | AblationConfig | None) -> Iterator[AblationConfig]:
    cfg = flags if isinstance(flags, AblationConfig) else AblationConfig.from_flags(flags)
    token = _CURRENT_ABLATION.set(cfg)
    try:
        yield cfg
    finally:
        _CURRENT_ABLATION.reset(token)
