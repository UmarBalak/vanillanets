"""Configurable CLI monitoring for VanillaNets."""

from .config import ConfigurationError, DiagnosticConfig, MonitoringConfig, ObservationConfig
from .diagnostics import DiagnosticAnalyzer
from .live import LiveMonitor
from .observations import (
    DiagnosticFinding,
    LayerSnapshot,
    LossTrend,
    ParameterObservation,
    TensorStats,
    TrainingSnapshot,
    TrainingSummary,
)
from .pipeline import ObservationPipeline
from .renderers import print_classification_report

__all__ = [
    "ConfigurationError",
    "DiagnosticAnalyzer",
    "DiagnosticConfig",
    "DiagnosticFinding",
    "LayerSnapshot",
    "LiveMonitor",
    "LossTrend",
    "MonitoringConfig",
    "ObservationPipeline",
    "ObservationConfig",
    "ParameterObservation",
    "TensorStats",
    "TrainingSnapshot",
    "TrainingSummary",
    "print_classification_report",
]
