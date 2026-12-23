"""Normalized events for configurable CLI monitoring."""

import math
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np


def _is_real_scalar(value) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
    )


def json_safe(value):
    """Convert NumPy scalars and arrays to JSON-safe values."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def scalar_logs(logs, *, allow_nonfinite: bool = False) -> Dict[str, Any]:
    """Return real scalar logs only, never arrays, booleans, or complex values."""
    result: Dict[str, Any] = {}
    for name, value in logs.items():
        if type(value) is float or type(value) is int:
            if allow_nonfinite or type(value) is int or math.isfinite(value):
                result[str(name)] = value
            continue
        if not _is_real_scalar(value):
            continue
        if isinstance(value, np.floating):
            py_value = float(value)
        elif isinstance(value, np.integer):
            py_value = int(value)
        else:
            py_value = value
        if isinstance(py_value, float) and not math.isfinite(py_value):
            if allow_nonfinite:
                result[str(name)] = py_value
            continue
        result[str(name)] = py_value
    return result


@dataclass(frozen=True)
class MonitorEvent:
    """A scalar-only, lifecycle-normalized monitor event."""

    kind: str
    epoch: int
    batch: int
    batches: int
    step: int
    total_epochs: int
    logs: Dict[str, Any]
    health: List[Dict[str, Any]]

    @classmethod
    def from_context(cls, ctx, kind: str) -> "MonitorEvent":
        health = json_safe(ctx.logs.get("health", []))
        if not isinstance(health, list):
            health = []
        return cls(
            kind=kind,
            epoch=int(ctx.epoch),
            batch=int(ctx.batch_index),
            batches=int(ctx.batches_per_epoch),
            step=int(ctx.step),
            total_epochs=int(ctx.total_epochs),
            logs=scalar_logs(ctx.logs, allow_nonfinite=True),
            health=health,
        )

    @classmethod
    def from_dict(cls, event: Dict[str, Any], ctx) -> "MonitorEvent":
        logs = event.get("logs", {})
        health = event.get("health", [])
        return cls(
            kind=event.get("event", "step"),
            epoch=int(event.get("epoch", ctx.epoch)),
            batch=int(event.get("batch", ctx.batch_index)),
            batches=int(event.get("batches", ctx.batches_per_epoch)),
            step=int(event.get("step", ctx.step)),
            total_epochs=int(ctx.total_epochs),
            logs=scalar_logs(logs, allow_nonfinite=True),
            health=json_safe(health) if isinstance(health, list) else [],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.kind,
            "epoch": self.epoch,
            "batch": self.batch,
            "batches": self.batches,
            "step": self.step,
            "logs": scalar_logs(self.logs, allow_nonfinite=False),
            "health": list(self.health),
        }
