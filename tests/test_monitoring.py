"""Tests for configurable CLI monitoring."""

import json
import io

import pytest

from vanillanets.callbacks import TrainingContext
from vanillanets.monitoring.cli import main
from vanillanets.monitoring.config import ConfigurationError, MonitoringConfig
from vanillanets.monitoring.events import MonitorEvent
from vanillanets.monitoring.live import LiveMonitor
from vanillanets.monitoring.presenters import MonitorPresenter


def test_built_in_config_is_valid_and_balanced():
    config = MonitoringConfig.load(source="none", env=False, auto_init=False)

    assert config.profile == "balanced"
    assert config.refresh_per_second == 20
    assert config.sampling.every == 5
    assert config.scope.steps is True


def test_project_config_overrides_user_config(tmp_path):
    user_path = tmp_path / "user.toml"
    project_path = tmp_path / ".vanillanets.toml"
    user_path.write_text(
        """
[monitor]
profile = "minimal"

[monitor.sampling]
every = 3
""",
        encoding="utf-8",
    )
    project_path.write_text(
        """
[monitor]
profile = "detailed"

[monitor.sampling]
history_size = 50
""",
        encoding="utf-8",
    )

    config = MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
        auto_init=False,
    )

    assert config.profile == "detailed"
    assert config.sampling.every == 3
    assert config.sampling.history_size == 50


def test_invalid_config_has_precise_error(tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text(
        """
[monitor.sampling]
every = 0
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="sampling.every"):
        MonitoringConfig.load(
            source="project",
            project_path=path,
            env=False,
            auto_init=False,
        )


def test_environment_overrides_are_applied(monkeypatch):
    monkeypatch.setenv("VANILLANETS_MONITOR_PROFILE", "detailed")
    monkeypatch.setenv("VANILLANETS_MONITOR_DETAIL", "minimal")
    monkeypatch.setenv("VANILLANETS_MONITOR_FOCUS", "loss,metrics")
    monkeypatch.setenv("VANILLANETS_MONITOR_METRICS", "r2")
    monkeypatch.setenv("VANILLANETS_MONITOR_SCOPE", "steps")
    monkeypatch.setenv("VANILLANETS_MONITOR_EVERY", "2")
    monkeypatch.setenv("VANILLANETS_MONITOR_REFRESH", "12")
    monkeypatch.setenv("VANILLANETS_MONITOR_HISTORY_SIZE", "25")

    config = MonitoringConfig.load(source="none", env=True, auto_init=False)

    assert config.profile == "detailed"
    assert config.detail.level == "minimal"
    assert config.focus.concepts == ["loss", "metrics"]
    assert config.focus.metrics == ["r2"]
    assert config.scope.epochs is False
    assert config.scope.batches is False
    assert config.scope.steps is True
    assert config.sampling.every == 2
    assert config.refresh_per_second == 12
    assert config.sampling.history_size == 25


def test_invalid_environment_number_has_precise_error(monkeypatch):
    monkeypatch.setenv("VANILLANETS_MONITOR_EVERY", "many")

    with pytest.raises(ConfigurationError, match="VANILLANETS_MONITOR_EVERY"):
        MonitoringConfig.load(source="none", env=True, auto_init=False)


def test_bootstrap_creates_valid_user_config(tmp_path):
    path = tmp_path / "vanillanets" / "monitor.toml"

    created = MonitoringConfig.bootstrap(user_path=path)
    config = MonitoringConfig.load(
        source="user",
        user_path=path,
        env=False,
        auto_init=False,
    )

    assert created == path
    assert path.exists()
    assert config.profile == "balanced"


def test_auto_init_creates_user_and_project_configs(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"

    config = MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
        auto_init=True,
    )

    assert user_path.exists()
    assert project_path.exists()
    assert config.profile == "balanced"


def test_file_auto_init_false_prevents_project_bootstrap(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"
    user_path.parent.mkdir(parents=True)
    user_path.write_text(
        """
[monitor.bootstrap]
auto_init = false
""",
        encoding="utf-8",
    )

    MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
    )

    assert user_path.exists()
    assert not project_path.exists()


def test_project_file_auto_init_false_prevents_user_bootstrap(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"
    project_path.parent.mkdir(parents=True)
    project_path.write_text(
        """
[monitor.bootstrap]
auto_init = false
""",
        encoding="utf-8",
    )

    MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
    )

    assert not user_path.exists()
    assert project_path.exists()


def test_explicit_auto_init_overrides_file_setting(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"
    user_path.parent.mkdir(parents=True)
    user_path.write_text(
        """
[monitor.bootstrap]
auto_init = false
""",
        encoding="utf-8",
    )

    MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
        auto_init=True,
    )

    assert project_path.exists()


def test_explicit_auto_init_false_prevents_bootstrap(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"

    MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
        auto_init=False,
    )

    assert not user_path.exists()
    assert not project_path.exists()


def test_environment_auto_init_false_prevents_bootstrap(tmp_path, monkeypatch):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"
    monkeypatch.setenv("VANILLANETS_MONITOR_AUTO_INIT", "false")

    MonitoringConfig.load(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=True,
    )

    assert not user_path.exists()
    assert not project_path.exists()


def test_live_monitor_first_use_bootstraps_project_config(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"

    monitor = LiveMonitor.from_config(
        source="auto",
        user_path=user_path,
        project_path=project_path,
        env=False,
        auto_init=True,
    )

    assert user_path.exists()
    assert project_path.exists()
    assert monitor.config.profile == "balanced"


def test_live_monitor_constructor_bootstraps_project_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))

    monitor = LiveMonitor(env=False)

    assert (tmp_path / ".vanillanets.toml").exists()
    assert (tmp_path / "appdata" / "vanillanets" / "monitor.toml").exists()
    assert monitor.config.profile == "balanced"


def test_project_source_auto_init_creates_only_project_config(tmp_path):
    user_path = tmp_path / "user" / "monitor.toml"
    project_path = tmp_path / "project" / ".vanillanets.toml"

    MonitoringConfig.load(
        source="project",
        user_path=user_path,
        project_path=project_path,
        env=False,
        auto_init=True,
    )

    assert not user_path.exists()
    assert project_path.exists()


def test_presenter_applies_detail_and_concept_focus():
    config = MonitoringConfig.load(
        source="none",
        env=False,
        auto_init=False,
        overrides={
            "profile": "balanced",
            "detail": "minimal",
            "focus": ["loss"],
            "every": 1,
        },
    )
    event = MonitorEvent(
        kind="step",
        epoch=1,
        batch=1,
        batches=2,
        step=1,
        total_epochs=1,
        logs={"loss": 0.5, "lr": 0.01, "r2": 0.8, "val_loss": 0.6},
        health=[],
    )

    presentation = MonitorPresenter().present(
        event,
        config,
        [0.5],
        started_at=None,
    )

    assert presentation.loss == 0.5
    assert presentation.metrics == {}
    assert presentation.validation == {}
    assert presentation.learning_rate is None
    assert presentation.loss_history == ()


def test_presenter_focus_metrics_filters_all_metrics():
    config = MonitoringConfig.load(
        source="none",
        env=False,
        auto_init=False,
        overrides={
            "profile": "detailed",
            "detail": "detailed",
            "focus": ["loss", "metrics"],
            "every": 1,
        },
    )
    config = MonitoringConfig._from_dict(
        {
            **config.to_dict(),
            "detail": {
                **config.to_dict()["detail"],
                "metrics": "all",
            },
            "focus": {
                **config.to_dict()["focus"],
                "metrics": ["r2", "mae"],
            },
        }
    )
    event = MonitorEvent(
        kind="step",
        epoch=1,
        batch=1,
        batches=1,
        step=1,
        total_epochs=1,
        logs={"loss": 0.5, "r2": 0.8, "mae": 0.2, "rmse": 0.3},
        health=[],
    )

    presentation = MonitorPresenter().present(
        event,
        config,
        [0.5],
        started_at=None,
    )

    assert set(presentation.metrics) == {"r2", "mae"}


def test_detailed_rich_render_uses_higher_precision():
    pytest.importorskip("rich")
    from rich.console import Console

    config = MonitoringConfig.load(
        source="none",
        env=False,
        auto_init=False,
        overrides={
            "profile": "detailed",
            "detail": "detailed",
            "focus": ["loss", "metrics"],
            "every": 1,
        },
    )
    monitor = LiveMonitor(config=config)
    ctx = TrainingContext(model=None, epoch=1, total_epochs=1, total_steps=200)
    monitor.on_train_begin(ctx)
    event = MonitorEvent(
        kind="step",
        epoch=1,
        batch=1,
        batches=1,
        step=1,
        total_epochs=1,
        logs={"loss": 0.123456789, "r2": 0.987654321},
        health=[],
    )
    monitor.losses.append(0.123456789)
    output = io.StringIO()
    try:
        Console(file=output, force_terminal=True, width=100).print(
            monitor._render_rich(event, ctx)
        )
        rendered = output.getvalue()
        assert "0.1234568" in rendered
        assert "0.987654" in rendered
    finally:
        monitor.on_train_end(ctx)


def test_loss_trend_stays_on_one_line():
    pytest.importorskip("rich")
    from rich.console import Console

    config = MonitoringConfig.load(
        source="none",
        env=False,
        auto_init=False,
        overrides={
            "profile": "detailed",
            "detail": "detailed",
            "focus": ["loss"],
            "every": 1,
        },
    )
    monitor = LiveMonitor(config=config)
    ctx = TrainingContext(model=None, epoch=1, total_epochs=1, total_steps=200)
    monitor.on_train_begin(ctx)
    for index in range(200):
        monitor._trend.append(float(index))
    event = MonitorEvent(
        kind="step",
        epoch=1,
        batch=1,
        batches=1,
        step=1,
        total_epochs=1,
        logs={"loss": 199.0},
        health=[],
    )
    output = io.StringIO()
    try:
        Console(
            file=output,
            force_terminal=False,
            width=100,
            color_system=None,
        ).print(monitor._render_rich(event, ctx))
        lines = output.getvalue().splitlines()
        spark_glyphs = "▁▂▃▄▅▆▇█"
        trend_lines = [
            line
            for line in lines
            if "Loss trend" in line
            or any(glyph in line for glyph in spark_glyphs)
        ]
        assert len(trend_lines) == 1
        assert "Loss trend" in trend_lines[0]
    finally:
        monitor.on_train_end(ctx)


def test_live_monitor_from_config_applies_api_overrides():
    monitor = LiveMonitor.from_config(
        source="none",
        env=False,
        profile="detailed",
        focus=["loss"],
        detail="minimal",
        scope=["steps"],
        every=2,
        refresh_per_second=15,
        history_size=30,
        auto_init=False,
    )

    assert monitor.config.profile == "detailed"
    assert monitor.config.detail.level == "minimal"
    assert monitor.config.focus.concepts == ["loss"]
    assert monitor.config.scope.epochs is False
    assert monitor.config.scope.batches is False
    assert monitor.config.scope.steps is True
    assert monitor.every == 2
    assert monitor.refresh_per_second == 15
    assert monitor.history_size == 30


def test_minimal_rich_panel_only_shows_configured_concepts():
    pytest.importorskip("rich")
    from rich.console import Console

    monitor = LiveMonitor.from_config(
        source="none",
        env=False,
        profile="minimal",
        focus=["loss"],
        detail="minimal",
        scope=["steps"],
        auto_init=False,
    )
    ctx = TrainingContext(model=None, epoch=1, total_epochs=1)
    monitor.on_train_begin(ctx)
    event = MonitorEvent(
        kind="step",
        epoch=1,
        batch=1,
        batches=1,
        step=1,
        total_epochs=1,
        logs={"loss": 0.5, "lr": 0.01, "r2": 0.8},
        health=[],
    )
    monitor.losses.append(0.5)
    output = io.StringIO()
    try:
        Console(file=output, force_terminal=True, width=100).print(
            monitor._render_rich(event, ctx)
        )
        rendered = output.getvalue()
        assert "Loss" in rendered
        assert "Learning rate" not in rendered
        assert "Metrics" not in rendered
        assert "Samples" not in rendered
    finally:
        monitor.on_train_end(ctx)


def test_rich_renderer_reconfigures_windows_stdout(monkeypatch):
    pytest.importorskip("rich")
    from vanillanets.monitoring.renderers import _ensure_utf8_stream

    calls = []
    stream = type(
        "Stream",
        (),
        {
            "encoding": "cp1252",
            "reconfigure": lambda self, **kwargs: calls.append(kwargs),
        },
    )()
    monkeypatch.setattr("vanillanets.monitoring.renderers.sys.platform", "win32")
    monkeypatch.setattr("vanillanets.monitoring.renderers.sys.stdout", stream)

    _ensure_utf8_stream(stream)

    assert calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_monitor_cli_init_validate_and_show(tmp_path, capsys):
    path = tmp_path / "monitor.toml"
    project_path = tmp_path / ".vanillanets.toml"

    assert main(
        [
            "monitor",
            "init",
            "--path",
            str(path),
            "--project-path",
            str(project_path),
        ]
    ) == 0
    assert path.exists()
    assert project_path.exists()
    assert main(["monitor", "validate", "--source", "none"]) == 0
    assert main(["monitor", "show", "--source", "none"]) == 0

    output = capsys.readouterr().out
    assert "User monitoring config:" in output
    assert "Project monitoring config:" in output
    assert "Monitoring configuration is valid" in output
    assert json.loads(output.split("Monitoring configuration is valid", 1)[1])[
        "profile"
    ] == "balanced"
