"""Configuration loading, validation, and bootstrap for CLI monitoring."""

import os
import sys
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tomllib
except ImportError:
    import tomli as tomllib


class ConfigurationError(ValueError):
    """Raised when monitoring configuration is invalid."""


@dataclass(frozen=True)
class ScopeConfig:
    epochs: bool = True
    batches: bool = True
    steps: bool = True


@dataclass(frozen=True)
class DetailConfig:
    level: str = "normal"
    metrics: str = "all"
    loss_history: bool = True
    learning_rate: bool = True
    eta: bool = True
    health: bool = True
    full_layer_table: bool = False


@dataclass(frozen=True)
class FocusConfig:
    concepts: List[str]
    metrics: List[str]


@dataclass(frozen=True)
class SamplingConfig:
    every: int = 5
    history_size: int = 80


@dataclass(frozen=True)
class BootstrapConfig:
    auto_init: bool = True


@dataclass(frozen=True)
class ObservationConfig:
    layer_every: int = 10
    update_every: int = 50
    diagnostic_every: int = 1
    history_size: int = 80
    finding_limit: int = 80
    validation_every: int = 1
    detailed: bool = True
    optimizer_state: bool = True
    stage_timing: bool = False
    histogram_bins: int = 0


@dataclass(frozen=True)
class DiagnosticConfig:
    weak_gradient_threshold: float = 1e-8
    gradient_flow_ratio: float = 0.01
    exploding_gradient_threshold: float = 1e3
    dead_relu_threshold: float = 0.9
    saturation_threshold: float = 0.95
    large_update_threshold: float = 0.1
    negligible_update_threshold: float = 1e-8
    spike_factor: float = 5.0
    min_loss_spike: float = 1e-3
    min_improvement: float = 1e-6
    persistence_steps: int = 20
    convergence_window: int = 20


def _read_settings(data, name, settings_type):
    location = f"monitor.{name}"
    defaults = settings_type()
    configured = data.get(name, {})
    if not isinstance(configured, dict):
        raise ConfigurationError(f"{location} must be a table")
    _validate_keys(configured, {item.name for item in fields(defaults)}, location)
    parsed = {}
    for key, value in configured.items():
        kind = type(getattr(defaults, key))
        reader = {int: _integer, float: _number, bool: _boolean}[kind]
        parsed[key] = reader({key: value}, key, f"{location}.{key}")
        if kind is bool:
            continue
        minimum = 0 if key in ("histogram_bins", "validation_every") or kind is float else 1
        if not math.isfinite(value) or value < minimum:
            raise ConfigurationError(f"{location}.{key} must be finite and at least {minimum}")
        if key in ("dead_relu_threshold", "saturation_threshold", "gradient_flow_ratio") and value > 1:
            raise ConfigurationError(f"{location}.{key} must be at most 1")
        if key == "histogram_bins" and value > 256:
            raise ConfigurationError(f"{location}.{key} must be at most 256")
    return settings_type(**parsed)


@dataclass(frozen=True)
class MonitoringConfig:
    """Resolved monitoring configuration."""

    profile: str
    refresh_per_second: float
    scope: ScopeConfig
    detail: DetailConfig
    focus: FocusConfig
    sampling: SamplingConfig
    bootstrap: BootstrapConfig
    observations: ObservationConfig = ObservationConfig()
    diagnostics: DiagnosticConfig = DiagnosticConfig()

    @classmethod
    def load(
        cls,
        *,
        source: str = "auto",
        project_path: Optional[Path] = None,
        user_path: Optional[Path] = None,
        env: bool = True,
        overrides: Optional[Dict[str, Any]] = None,
        auto_init: Optional[bool] = None,
    ) -> "MonitoringConfig":
        """Load and validate effective monitoring configuration."""
        if source not in ("auto", "user", "project", "none"):
            raise ConfigurationError(
                "source must be 'auto', 'user', 'project', or 'none'"
            )
        if auto_init is not None and not isinstance(auto_init, bool):
            raise ConfigurationError("auto_init must be a boolean or None")

        built_in = _load_default_config()
        base = dict(built_in["monitor"])
        raw = {}

        resolved_user_path = Path(user_path) if user_path is not None else user_config_path()
        resolved_project_path = (
            Path(project_path)
            if project_path is not None
            else _project_config_path()
        )

        raw = _load_existing_config(
            source=source,
            user_path=resolved_user_path,
            project_path=resolved_project_path,
        )
        if env:
            raw = _deep_merge(raw, _environment_overrides())
        if overrides:
            raw = _deep_merge(raw, _normalize_overrides(overrides))

        should_auto_init = auto_init
        if should_auto_init is None:
            should_auto_init = _auto_init_setting(raw, base)

        if source != "none" and should_auto_init:
            if source in ("auto", "user"):
                cls.bootstrap(user_path=resolved_user_path)
            if source in ("auto", "project"):
                cls.bootstrap_project(project_path=resolved_project_path)

        raw = _load_existing_config(
            source=source,
            user_path=resolved_user_path,
            project_path=resolved_project_path,
        )
        if env:
            raw = _deep_merge(raw, _environment_overrides())
        if overrides:
            raw = _deep_merge(raw, _normalize_overrides(overrides))

        monitor = raw.get("monitor", {})
        profile = monitor.get("profile", base.get("profile", "balanced"))
        profile_values = PROFILE_OVERRIDES.get(profile)
        if profile_values is None:
            raise ConfigurationError(
                f"Unknown monitoring profile {profile!r}; "
                f"expected one of {', '.join(sorted(PROFILE_OVERRIDES))}"
            )

        merged = _deep_merge(base, profile_values)
        merged = _deep_merge(merged, monitor)
        merged["profile"] = profile
        return cls._from_dict(merged)

    @classmethod
    def bootstrap(
        cls,
        *,
        user_path: Optional[Path] = None,
        force: bool = False,
    ) -> Path:
        """Create a per-user config from the shipped template."""
        path = Path(user_path) if user_path is not None else user_config_path()
        if path.exists() and not force:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_default_template(), encoding="utf-8")
        return path

    @classmethod
    def bootstrap_project(
        cls,
        *,
        project_path: Optional[Path] = None,
        force: bool = False,
    ) -> Path:
        """Create the project config from the shipped template."""
        path = (
            Path(project_path)
            if project_path is not None
            else _project_config_path()
        )
        if path.exists() and not force:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_default_template(), encoding="utf-8")
        return path

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "MonitoringConfig":
        _validate_keys(
            data,
            {
                "profile",
                "refresh_per_second",
                "scope",
                "detail",
                "focus",
                "sampling",
                "bootstrap",
                "observations",
                "diagnostics",
            },
            "monitor",
        )

        profile = _string(data, "profile", "monitor.profile")
        if profile not in PROFILE_OVERRIDES:
            raise ConfigurationError(
                f"Unknown monitoring profile {profile!r}; "
                f"expected one of {', '.join(sorted(PROFILE_OVERRIDES))}"
            )

        refresh = _number(data, "refresh_per_second", "monitor.refresh_per_second")
        if refresh <= 0:
            raise ConfigurationError("monitor.refresh_per_second must be positive")

        scope_data = _mapping(data, "scope", "monitor.scope")
        _validate_keys(scope_data, {"epochs", "batches", "steps"}, "monitor.scope")
        scope = ScopeConfig(
            epochs=_boolean(scope_data, "epochs", "monitor.scope.epochs"),
            batches=_boolean(scope_data, "batches", "monitor.scope.batches"),
            steps=_boolean(scope_data, "steps", "monitor.scope.steps"),
        )

        detail_data = _mapping(data, "detail", "monitor.detail")
        _validate_keys(
            detail_data,
            {"level", "metrics", "loss_history", "learning_rate", "eta", "health",
             "full_layer_table"},
            "monitor.detail",
        )
        level = _string(detail_data, "level", "monitor.detail.level")
        if level not in ("minimal", "normal", "detailed", "debug"):
            raise ConfigurationError(
                "monitor.detail.level must be minimal, normal, detailed, or debug"
            )
        metrics = _string(detail_data, "metrics", "monitor.detail.metrics")
        if metrics not in ("all", "selected", "none"):
            raise ConfigurationError(
                "monitor.detail.metrics must be all, selected, or none"
            )
        detail = DetailConfig(
            level=level,
            metrics=metrics,
            loss_history=_boolean(
                detail_data, "loss_history", "monitor.detail.loss_history"
            ),
            learning_rate=_boolean(
                detail_data, "learning_rate", "monitor.detail.learning_rate"
            ),
            eta=_boolean(detail_data, "eta", "monitor.detail.eta"),
            health=_boolean(detail_data, "health", "monitor.detail.health"),
            full_layer_table=_boolean(
                {"full_layer_table": detail_data.get("full_layer_table", False)},
                "full_layer_table", "monitor.detail.full_layer_table",
            ),
        )

        focus_data = _mapping(data, "focus", "monitor.focus")
        _validate_keys(focus_data, {"concepts", "metrics"}, "monitor.focus")
        concepts = _string_list(
            focus_data, "concepts", "monitor.focus.concepts"
        )
        unknown_concepts = set(concepts) - {
            "loss",
            "optimization",
            "metrics",
            "validation",
            "health",
        }
        if unknown_concepts:
            raise ConfigurationError(
                "Unknown monitoring concepts: "
                + ", ".join(sorted(unknown_concepts))
            )
        focus = FocusConfig(
            concepts=concepts,
            metrics=_string_list(
                focus_data, "metrics", "monitor.focus.metrics"
            ),
        )

        sampling_data = _mapping(data, "sampling", "monitor.sampling")
        _validate_keys(
            sampling_data, {"every", "history_size"}, "monitor.sampling"
        )
        every = _integer(sampling_data, "every", "monitor.sampling.every")
        history_size = _integer(
            sampling_data, "history_size", "monitor.sampling.history_size"
        )
        if every < 1:
            raise ConfigurationError("monitor.sampling.every must be positive")
        if history_size < 2:
            raise ConfigurationError(
                "monitor.sampling.history_size must be at least 2"
            )
        sampling = SamplingConfig(every=every, history_size=history_size)

        bootstrap_data = _mapping(data, "bootstrap", "monitor.bootstrap")
        _validate_keys(
            bootstrap_data, {"auto_init"}, "monitor.bootstrap"
        )
        bootstrap = BootstrapConfig(
            auto_init=_boolean(
                bootstrap_data, "auto_init", "monitor.bootstrap.auto_init"
            )
        )

        return cls(
            profile=profile,
            refresh_per_second=refresh,
            scope=scope,
            detail=detail,
            focus=focus,
            sampling=sampling,
            bootstrap=bootstrap,
            observations=_read_settings(data, "observations", ObservationConfig),
            diagnostics=_read_settings(data, "diagnostics", DiagnosticConfig),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return the resolved configuration as a plain dictionary."""
        return {
            "profile": self.profile,
            "refresh_per_second": self.refresh_per_second,
            "scope": {
                "epochs": self.scope.epochs,
                "batches": self.scope.batches,
                "steps": self.scope.steps,
            },
            "detail": {
                "level": self.detail.level,
                "metrics": self.detail.metrics,
                "loss_history": self.detail.loss_history,
                "learning_rate": self.detail.learning_rate,
                "eta": self.detail.eta,
                "health": self.detail.health,
                "full_layer_table": self.detail.full_layer_table,
            },
            "focus": {
                "concepts": list(self.focus.concepts),
                "metrics": list(self.focus.metrics),
            },
            "sampling": {
                "every": self.sampling.every,
                "history_size": self.sampling.history_size,
            },
            "bootstrap": {"auto_init": self.bootstrap.auto_init},
            "observations": asdict(self.observations),
            "diagnostics": asdict(self.diagnostics),
        }


PROFILE_OVERRIDES = {
    "minimal": {
        "observations": {"detailed": False, "optimizer_state": False, "validation_every": 0},
        "refresh_per_second": 10,
        "scope": {"epochs": True, "batches": False, "steps": False},
        "detail": {
            "level": "minimal",
            "metrics": "none",
            "loss_history": False,
            "learning_rate": False,
            "eta": False,
            "health": False,
        },
        "focus": {"concepts": ["loss"], "metrics": []},
        "sampling": {"every": 10, "history_size": 20},
    },
    "balanced": {
        "refresh_per_second": 20,
        "scope": {"epochs": True, "batches": True, "steps": True},
        "detail": {
            "level": "normal",
            "metrics": "all",
            "loss_history": True,
            "learning_rate": True,
            "eta": True,
            "health": True,
        },
        "focus": {
            "concepts": [
                "loss",
                "optimization",
                "metrics",
                "validation",
                "health",
            ],
            "metrics": [],
        },
        "sampling": {"every": 5, "history_size": 80},
    },
    "detailed": {
        "refresh_per_second": 30,
        "scope": {"epochs": True, "batches": True, "steps": True},
        "detail": {
            "level": "detailed",
            "metrics": "all",
            "loss_history": True,
            "learning_rate": True,
            "eta": True,
            "health": True,
        },
        "focus": {
            "concepts": [
                "loss",
                "optimization",
                "metrics",
                "validation",
                "health",
            ],
            "metrics": [],
        },
        "sampling": {"every": 1, "history_size": 200},
    },
    "debug": {
        "observations": {
            "layer_every": 5,
            "update_every": 20,
            "stage_timing": True,
        },
        "refresh_per_second": 60,
        "scope": {"epochs": True, "batches": True, "steps": True},
        "detail": {
            "level": "debug",
            "metrics": "all",
            "loss_history": True,
            "learning_rate": True,
            "eta": True,
            "health": True,
        },
        "focus": {
            "concepts": [
                "loss",
                "optimization",
                "metrics",
                "validation",
                "health",
            ],
            "metrics": [],
        },
        "sampling": {"every": 1, "history_size": 500},
    },
}

PROFILE_OVERRIDES["efficient"] = {
    **PROFILE_OVERRIDES["balanced"],
    "refresh_per_second": 4,
    "observations": {"layer_every": 50, "update_every": 50},
}
PROFILE_OVERRIDES["basic"] = {
    **PROFILE_OVERRIDES["balanced"],
    "refresh_per_second": 4,
    "observations": {"detailed": False, "optimizer_state": False},
}
PROFILE_OVERRIDES["learning"] = {
    **PROFILE_OVERRIDES["detailed"],
    "refresh_per_second": 4,
    "observations": {"optimizer_state": False},
}
PROFILE_OVERRIDES["interactive"] = {
    **PROFILE_OVERRIDES["learning"],
    "sampling": {"every": 5, "history_size": 200},
    "observations": {"optimizer_state": False, "layer_every": 50, "update_every": 50},
}


def user_config_path() -> Path:
    """Return the platform-specific per-user monitoring config path."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "vanillanets" / "monitor.toml"


def _project_config_path() -> Path:
    configured = os.environ.get("VANILLANETS_MONITOR_CONFIG")
    return Path(configured) if configured else Path.cwd() / ".vanillanets.toml"


def _load_default_config() -> Dict[str, Any]:
    template = Path(__file__).with_name("default.toml")
    return tomllib.loads(template.read_text(encoding="utf-8"))


def _load_existing_config(
    *,
    source: str,
    user_path: Path,
    project_path: Path,
) -> Dict[str, Any]:
    raw: Dict[str, Any] = {}
    if source in ("auto", "user") and user_path.exists():
        raw = _deep_merge(raw, _load_toml(user_path))
    if source in ("auto", "project") and project_path.exists():
        raw = _deep_merge(raw, _load_toml(project_path))
    return raw


def _auto_init_setting(raw: Dict[str, Any], base: Dict[str, Any]) -> bool:
    monitor = raw.get("monitor", {})
    if not isinstance(monitor, dict):
        raise ConfigurationError("monitor must be a table")
    bootstrap = monitor.get("bootstrap", {})
    if not isinstance(bootstrap, dict):
        raise ConfigurationError("monitor.bootstrap must be a table")
    value = bootstrap.get("auto_init", base.get("bootstrap", {}).get("auto_init", True))
    if not isinstance(value, bool):
        raise ConfigurationError("monitor.bootstrap.auto_init must be a boolean")
    return value


def _default_template() -> str:
    template = Path(__file__).with_name("default.toml").read_text(encoding="utf-8")
    lines = ["# Uncomment a setting below to override the selected profile."]
    for line in template.splitlines():
        key = line.partition("=")[0].strip()
        if "=" in line and not line.startswith("#") and key not in {"profile", "auto_init"}:
            line = "# " + line
        lines.append(line)
    return "\n".join(lines) + "\n"


def _load_toml(path: Path) -> Dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError(f"Could not load config {path}: {exc}") from exc


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _environment_overrides() -> Dict[str, Any]:
    monitor: Dict[str, Any] = {}
    profile = os.environ.get("VANILLANETS_MONITOR_PROFILE")
    if profile:
        monitor["profile"] = profile

    auto_init = os.environ.get("VANILLANETS_MONITOR_AUTO_INIT")
    if auto_init:
        monitor.setdefault("bootstrap", {})["auto_init"] = _environment_boolean(
            "VANILLANETS_MONITOR_AUTO_INIT",
            auto_init,
        )

    detail = os.environ.get("VANILLANETS_MONITOR_DETAIL")
    if detail:
        monitor.setdefault("detail", {})["level"] = detail

    focus = os.environ.get("VANILLANETS_MONITOR_FOCUS")
    if focus:
        monitor.setdefault("focus", {})["concepts"] = _csv(focus)

    metrics = os.environ.get("VANILLANETS_MONITOR_METRICS")
    if metrics:
        monitor.setdefault("focus", {})["metrics"] = _csv(metrics)

    scope = os.environ.get("VANILLANETS_MONITOR_SCOPE")
    if scope:
        selected = set(_csv(scope))
        monitor["scope"] = {
            "epochs": "epochs" in selected,
            "batches": "batches" in selected,
            "steps": "steps" in selected,
        }

    every = os.environ.get("VANILLANETS_MONITOR_EVERY")
    if every:
        try:
            monitor.setdefault("sampling", {})["every"] = int(every)
        except ValueError as exc:
            raise ConfigurationError(
                "VANILLANETS_MONITOR_EVERY must be an integer"
            ) from exc

    history_size = os.environ.get("VANILLANETS_MONITOR_HISTORY_SIZE")
    if history_size:
        try:
            monitor.setdefault("sampling", {})["history_size"] = int(history_size)
        except ValueError as exc:
            raise ConfigurationError(
                "VANILLANETS_MONITOR_HISTORY_SIZE must be an integer"
            ) from exc

    refresh = os.environ.get("VANILLANETS_MONITOR_REFRESH")
    if refresh:
        try:
            monitor["refresh_per_second"] = float(refresh)
        except ValueError as exc:
            raise ConfigurationError(
                "VANILLANETS_MONITOR_REFRESH must be a number"
            ) from exc

    return {"monitor": monitor} if monitor else {}


def _normalize_overrides(overrides: Dict[str, Any]) -> Dict[str, Any]:
    if "monitor" in overrides:
        return {"monitor": overrides["monitor"]}

    monitor: Dict[str, Any] = {}
    profile = overrides.get("profile")
    if profile is not None:
        monitor["profile"] = profile
    detail = overrides.get("detail")
    if detail is not None:
        monitor.setdefault("detail", {})["level"] = detail
    focus = overrides.get("focus")
    if focus is not None:
        if not isinstance(focus, (list, tuple)):
            raise ConfigurationError("focus must be a list of concept names")
        monitor.setdefault("focus", {})["concepts"] = list(focus)
    metrics = overrides.get("metrics")
    if metrics is not None:
        if not isinstance(metrics, (list, tuple)):
            raise ConfigurationError("metrics must be a list of metric names")
        monitor.setdefault("focus", {})["metrics"] = list(metrics)
    scope = overrides.get("scope")
    if scope is not None:
        if not isinstance(scope, (list, tuple)):
            raise ConfigurationError("scope must be a list of scope names")
        selected = set(scope)
        monitor["scope"] = {
            "epochs": "epochs" in selected,
            "batches": "batches" in selected,
            "steps": "steps" in selected,
        }
    if "every" in overrides:
        monitor.setdefault("sampling", {})["every"] = overrides["every"]
    if "history_size" in overrides:
        monitor.setdefault("sampling", {})["history_size"] = overrides["history_size"]
    if "refresh_per_second" in overrides:
        monitor["refresh_per_second"] = overrides["refresh_per_second"]
    if "auto_init" in overrides:
        monitor.setdefault("bootstrap", {})["auto_init"] = overrides["auto_init"]
    return {"monitor": monitor}


def _csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _environment_boolean(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ConfigurationError(
        f"{name} must be true/false, 1/0, yes/no, or on/off"
    )


def _validate_keys(data: Dict[str, Any], expected: set, location: str) -> None:
    unknown = set(data) - expected
    if unknown:
        raise ConfigurationError(
            f"Unknown keys in {location}: {', '.join(sorted(unknown))}"
        )


def _mapping(data: Dict[str, Any], key: str, location: str) -> Dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigurationError(f"{location} must be a table")
    return value


def _string(data: Dict[str, Any], key: str, location: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ConfigurationError(f"{location} must be a string")
    return value


def _number(data: Dict[str, Any], key: str, location: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{location} must be a number")
    return float(value)


def _integer(data: Dict[str, Any], key: str, location: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{location} must be an integer")
    return value


def _boolean(data: Dict[str, Any], key: str, location: str) -> bool:
    value = data.get(key)
    if not isinstance(value, bool):
        raise ConfigurationError(f"{location} must be a boolean")
    return value


def _string_list(data: Dict[str, Any], key: str, location: str) -> List[str]:
    value = data.get(key)
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ConfigurationError(f"{location} must be a list of strings")
    return list(value)
