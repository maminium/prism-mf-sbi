"""Chaste time-integration switch shared by both vertex models.

``timestep_mode``:

* ``"adaptive"`` — Chaste may sub-step a forward-Euler step when a vertex would
  move more than half the T1 threshold (``StepSizeException`` -> smaller dt).
  This is the Chaste default and the default for the proliferating model.
* ``"fixed"`` — fixed-step forward Euler at the nominal dt (default for the
  non-proliferating model).

Resolution order: ``PRISM_VERTEX_TIMESTEP_MODE`` (adaptive|fixed), then the
low-level ``PRISM_VERTEX_DISABLE_ADAPTIVE_DT`` (1 = fixed), then the per-model
default.
"""

from __future__ import annotations

import os
from typing import Mapping

TIMESTEP_MODES = ("adaptive", "fixed")
DEFAULT_TIMESTEP_MODE = {"proliferating_vertex": "adaptive", "nonproliferating_vertex": "fixed"}


def resolve_timestep_mode(model: str, env: Mapping[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    raw = str(env.get("PRISM_VERTEX_TIMESTEP_MODE", "")).strip().lower()
    if raw:
        if raw not in TIMESTEP_MODES:
            raise ValueError(f"PRISM_VERTEX_TIMESTEP_MODE must be one of {TIMESTEP_MODES}, got {raw!r}")
        return raw
    low = str(env.get("PRISM_VERTEX_DISABLE_ADAPTIVE_DT", "")).strip().lower()
    if low in {"1", "true", "yes"}:
        return "fixed"
    if low in {"0", "false", "no"}:
        return "adaptive"
    return DEFAULT_TIMESTEP_MODE[model]


def set_timestep_mode(mode: str) -> None:
    """Export the switch for this process and its simulator subprocesses."""
    mode = str(mode).strip().lower()
    if mode not in TIMESTEP_MODES:
        raise ValueError(f"timestep_mode must be one of {TIMESTEP_MODES}, got {mode!r}")
    os.environ["PRISM_VERTEX_TIMESTEP_MODE"] = mode
