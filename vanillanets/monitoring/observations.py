"""Typed, immutable observation contracts for neural-network monitoring."""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class TensorStats:
    """Compact descriptive statistics for a tensor."""

    shape: Tuple[int, ...]
    dtype: str
    element_count: int
    mean: Optional[float]
    std: Optional[float]
    minimum: Optional[float]
    maximum: Optional[float]
    l2_norm: Optional[float]
    rms: Optional[float]
    zero_fraction: Optional[float]
    finite_fraction: Optional[float]
    non_finite_count: int
    histogram: Optional[Tuple[Tuple[float, ...], Tuple[int, ...]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "element_count": self.element_count,
            "mean": self.mean,
            "std": self.std,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "l2_norm": self.l2_norm,
            "rms": self.rms,
            "zero_fraction": self.zero_fraction,
            "finite_fraction": self.finite_fraction,
            "non_finite_count": self.non_finite_count,
            "histogram": self.histogram,
        }


def tensor_stats(value: Any, *, histogram_bins: int = 0) -> TensorStats:
    """Summarize finite real entries without retaining the tensor."""
    array = np.asarray(value)
    shape, dtype, count = array.shape, str(array.dtype), array.size
    if not count or array.dtype.kind not in "biuf":
        return TensorStats(shape, dtype, count, None, None, None, None, None, None,
                           None, None, 0)

    numeric = array.astype(np.float64, copy=False)
    mask = np.isfinite(numeric)
    finite_count = int(np.count_nonzero(mask))
    missing = count - finite_count
    if not finite_count:
        return TensorStats(shape, dtype, count, None, None, None, None, None, None,
                           None, 0.0, missing)

    finite = numeric[mask] if missing else numeric
    minimum, maximum = float(finite.min()), float(finite.max())
    scale = max(abs(minimum), abs(maximum))
    if scale:
        scaled = finite / scale
        center = float(scaled.sum()) / finite_count
        mean = center * scale
        # Reuse the mean and variance to avoid another full reduction.
        residual = scaled - center
        residual *= residual
        variance = float(residual.sum()) / finite_count
        std = math.sqrt(variance) * scale
        rms = math.sqrt(variance + center * center) * scale
        l2_norm = rms * math.sqrt(finite_count)
    else:
        mean = std = rms = l2_norm = 0.0
    histogram = None
    if histogram_bins:
        # Adjacent floating-point values may have too few distinct bin edges.
        if minimum == maximum or maximum / scale - minimum / scale <= histogram_bins * np.finfo(float).eps:
            histogram = ((minimum, maximum), (finite_count,))
        else:
            bounds = minimum / scale, maximum / scale
            if finite_count <= 512:
                # Only interior edges split bins. Values on an edge go right.
                edges = np.linspace(*bounds, histogram_bins + 1)
                indices = np.searchsorted(edges[1:-1], scaled.ravel(), side="right")
                counts = np.bincount(indices, minlength=histogram_bins)
            else:
                counts, edges = np.histogram(scaled, bins=histogram_bins, range=bounds)
            histogram = (tuple((edges * scale).tolist()), tuple(counts.tolist()))

    return TensorStats(shape, dtype, count, mean, std, minimum, maximum, l2_norm, rms,
                       (finite_count - np.count_nonzero(finite)) / finite_count,
                       finite_count / count, missing, histogram)


@dataclass(frozen=True)
class ParameterObservation:
    """Statistics for one named parameter and its gradient/update."""

    name: str
    parameter: TensorStats
    gradient: Optional[TensorStats]
    update: Optional[TensorStats]
    pre_update_norm: Optional[float]
    update_to_parameter_ratio: Optional[float]
    optimizer_state: Mapping[str, TensorStats]
    pre_update_parameter: Optional[TensorStats] = None

    def __post_init__(self):
        object.__setattr__(self, "optimizer_state", MappingProxyType(dict(self.optimizer_state)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "parameter": self.parameter.to_dict(),
            "gradient": None if self.gradient is None else self.gradient.to_dict(),
            "update": None if self.update is None else self.update.to_dict(),
            "pre_update_norm": self.pre_update_norm,
            "pre_update_parameter": (None if self.pre_update_parameter is None
                                     else self.pre_update_parameter.to_dict()),
            "update_to_parameter_ratio": self.update_to_parameter_ratio,
            "optimizer_state": {
                name: stats.to_dict()
                for name, stats in self.optimizer_state.items()
            },
        }


@dataclass(frozen=True)
class LayerSnapshot:
    """Structured observations associated with one layer."""

    layer_id: str
    index: int
    layer_name: str
    layer_type: str
    input_shape: Optional[Tuple[int, ...]]
    output_shape: Optional[Tuple[int, ...]]
    activation: Optional[TensorStats]
    activation_gradient: Optional[TensorStats]
    parameters: Tuple[ParameterObservation, ...]
    activation_specific: Mapping[str, Any]
    observation_step: int

    def __post_init__(self):
        object.__setattr__(self, "activation_specific", MappingProxyType(dict(self.activation_specific)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "index": self.index,
            "layer_name": self.layer_name,
            "layer_type": self.layer_type,
            "input_shape": None
            if self.input_shape is None
            else list(self.input_shape),
            "output_shape": None
            if self.output_shape is None
            else list(self.output_shape),
            "activation": None
            if self.activation is None
            else self.activation.to_dict(),
            "activation_gradient": None
            if self.activation_gradient is None
            else self.activation_gradient.to_dict(),
            "parameters": [item.to_dict() for item in self.parameters],
            "activation_specific": dict(self.activation_specific),
            "observation_step": self.observation_step,
        }


@dataclass(frozen=True)
class DiagnosticFinding:
    """A structured diagnostic result."""

    code: str
    severity: str
    scope: str
    observed_value: Optional[float]
    threshold: Optional[float]
    step: int
    persistence: Optional[int]
    explanation: str
    layer_id: Optional[str] = None
    parameter_name: Optional[str] = None
    stage: Optional[str] = None
    occurrences: int = 1
    first_step: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "scope": self.scope,
            "layer_id": self.layer_id,
            "parameter_name": self.parameter_name,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
            "step": self.step,
            "persistence": self.persistence,
            "explanation": self.explanation,
            "stage": self.stage,
            "occurrences": self.occurrences,
            "first_step": self.first_step,
        }


@dataclass(frozen=True)
class TrainingSnapshot:
    """A coherent sampled training step or epoch snapshot."""

    run_id: str
    epoch: int
    batch: int
    global_step: int
    total_steps: int
    stage: str
    training_metrics: Mapping[str, float]
    validation_metrics: Mapping[str, float]
    learning_rate: Optional[float]
    timing: Mapping[str, float]
    input_stats: Optional[TensorStats]
    target_stats: Optional[TensorStats]
    layers: Tuple[LayerSnapshot, ...]
    findings: Tuple[DiagnosticFinding, ...]
    prediction_stats: Optional[TensorStats] = None
    batch_size: Optional[int] = None
    loss_reduction: Optional[str] = None
    optimizer_step: Optional[int] = None
    target_distribution: Optional[Tuple[float, ...]] = None
    convergence: Optional["LossTrend"] = None
    loss_components: Optional[Mapping[str, float]] = None
    run_step: Optional[int] = None

    def __post_init__(self):
        for name in ("training_metrics", "validation_metrics", "timing"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if self.loss_components is not None:
            object.__setattr__(self, "loss_components", MappingProxyType(dict(self.loss_components)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "epoch": self.epoch,
            "batch": self.batch,
            "global_step": self.global_step,
            "total_steps": self.total_steps,
            "stage": self.stage,
            "training_metrics": dict(self.training_metrics),
            "validation_metrics": dict(self.validation_metrics),
            "learning_rate": self.learning_rate,
            "timing": dict(self.timing),
            "input_stats": None
            if self.input_stats is None
            else self.input_stats.to_dict(),
            "target_stats": None
            if self.target_stats is None
            else self.target_stats.to_dict(),
            "layers": [item.to_dict() for item in self.layers],
            "findings": [item.to_dict() for item in self.findings],
            "prediction_stats": None if self.prediction_stats is None else self.prediction_stats.to_dict(),
            "batch_size": self.batch_size,
            "loss_reduction": self.loss_reduction,
            "optimizer_step": self.optimizer_step,
            "target_distribution": self.target_distribution,
            "convergence": None if self.convergence is None else vars(self.convergence).copy(),
            "loss_components": None if self.loss_components is None else dict(self.loss_components),
            "run_step": self.run_step,
        }


@dataclass(frozen=True)
class LossTrend:
    """Convergence evidence at the frequency of the enclosing snapshot."""

    best: Optional[float]
    rolling_mean: Optional[float]
    window_change: Optional[float]
    since_improvement: Optional[int]


@dataclass(frozen=True)
class TrainingSummary:
    """Status and final observations from one fit call."""

    run_id: str
    status: str
    completed_epochs: int
    completed_steps: int
    duration_seconds: float
    latest_step: Optional[TrainingSnapshot]
    latest_epoch: Optional[TrainingSnapshot]
    best_training: Mapping[str, float]
    best_validation: Mapping[str, float]
    findings: Tuple[DiagnosticFinding, ...]
    recording_path: Optional[str] = None
    incomplete_step: Optional[TrainingSnapshot] = None
    last_stage: Optional[str] = None
    monitoring_seconds: float = 0.0
    paused_seconds: float = 0.0
    delay_seconds: float = 0.0

    @property
    def training_seconds(self):
        return max(0.0, self.duration_seconds - self.monitoring_seconds - self.paused_seconds - self.delay_seconds)

    def __post_init__(self):
        for name in ("best_training", "best_validation"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def to_dict(self) -> Dict[str, Any]:
        result = vars(self).copy()
        result["training_seconds"] = self.training_seconds
        for name in ("latest_step", "latest_epoch", "incomplete_step"):
            snapshot = getattr(self, name)
            result[name] = None if snapshot is None else snapshot.to_dict()
        result["best_training"] = dict(self.best_training)
        result["best_validation"] = dict(self.best_validation)
        result["findings"] = [finding.to_dict() for finding in self.findings]
        return result
