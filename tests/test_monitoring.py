"""Tests for configurable CLI monitoring."""

import json
import io

import numpy as np
import pytest

from vanillanets import (
    Adam,
    BinaryCrossEntropy,
    DenseLayer,
    Model,
    Sigmoid,
)
from vanillanets.callbacks import TrainingContext
from vanillanets.monitoring.cli import main
from vanillanets.monitoring.config import ConfigurationError, MonitoringConfig
from vanillanets.monitoring.events import MonitorEvent
from vanillanets.monitoring.diagnostics import DiagnosticAnalyzer
from vanillanets.monitoring.live import LiveMonitor
from vanillanets.monitoring.observations import (
    LayerSnapshot,
    TrainingSnapshot,
    tensor_stats,
)
from vanillanets.monitoring.presenters import MonitorPresenter


def test_built_in_config_is_valid_and_balanced():
    config = MonitoringConfig.load(source="none", env=False, auto_init=False)

    assert config.profile == "balanced"
    assert config.refresh_per_second == 20
    assert config.sampling.every == 5
    assert config.scope.steps is True


def test_tensor_stats_match_numpy_reference_and_preserve_non_finite():
    values = np.array([[0.0, 1.0], [2.0, np.nan]])

    stats = tensor_stats(values)

    assert stats.shape == (2, 2)
    assert stats.dtype == "float64"
    assert stats.element_count == 4
    assert stats.mean == pytest.approx(1.0)
    assert stats.std == pytest.approx(np.std([0.0, 1.0, 2.0]))
    assert stats.minimum == 0.0
    assert stats.maximum == 2.0
    assert stats.l2_norm == pytest.approx(np.linalg.norm([0.0, 1.0, 2.0]))
    assert stats.rms == pytest.approx(np.sqrt(np.mean([0.0, 1.0, 4.0])))
    assert stats.zero_fraction == pytest.approx(1 / 3)
    assert stats.finite_fraction == pytest.approx(0.75)
    assert stats.non_finite_count == 1


@pytest.mark.parametrize("repeats", [1, 120])
def test_histogram_boundaries_and_nonfinite_values(repeats):
    values = np.tile([-2., -1., 0., 1., 2., np.inf, np.nan], repeats)
    stats = tensor_stats(values, histogram_bins=4)
    assert stats.histogram == ((-2., -1., 0., 1., 2.),
                               (repeats, repeats, repeats, 2 * repeats))
    assert stats.zero_fraction == pytest.approx(0.2)
    assert stats.non_finite_count == 2 * repeats


def test_tensor_stats_empty_tensor_marks_values_unavailable():
    stats = tensor_stats(np.empty((0, 3)))

    assert stats.shape == (0, 3)
    assert stats.element_count == 0
    assert stats.mean is None
    assert stats.std is None
    assert stats.zero_fraction is None
    assert stats.finite_fraction is None


def test_diagnostic_analyzer_reports_non_finite_evidence():
    layer = LayerSnapshot(
        layer_id="0:Dense",
        index=0,
        layer_name="Dense 01",
        layer_type="Dense",
        input_shape=(2, 2),
        output_shape=(2, 2),
        activation=tensor_stats(np.array([0.0, np.nan])),
        activation_gradient=None,
        parameters=(),
        activation_specific={},
        observation_step=1,
    )
    snapshot = TrainingSnapshot(
        run_id="test",
        epoch=1,
        batch=1,
        global_step=1,
        total_steps=1,
        stage="update_end",
        training_metrics={},
        validation_metrics={},
        learning_rate=None,
        timing={},
        input_stats=tensor_stats(np.array([1.0, np.inf])),
        target_stats=None,
        layers=(layer,),
        findings=(),
    )

    findings = DiagnosticAnalyzer().analyze(snapshot)

    assert {finding.code for finding in findings} == {
        "non_finite_input",
        "non_finite_activation",
    }
    assert all(finding.severity == "critical" for finding in findings)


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
    from vanillanets.monitoring.config import user_config_path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VANILLANETS_MONITOR_CONFIG", raising=False)

    monitor = LiveMonitor(env=False)

    assert (tmp_path / ".vanillanets.toml").exists()
    assert user_config_path().is_relative_to(tmp_path)
    assert user_config_path().is_file()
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


def test_loss_trend_has_labeled_axes():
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
        assert lines.count("Loss trend") == 1
        assert any(line.strip().startswith("199│") for line in lines)
        assert any(line.strip().startswith("└") for line in lines)
        assert any(line.strip().startswith("1 ") and line.endswith("200") for line in lines)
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


def test_live_monitor_exposes_structured_training_snapshot():
    model = Model()
    model.add(DenseLayer(2, 1, seed=1))
    model.add(Sigmoid())
    model.set(loss=BinaryCrossEntropy(), optimizer=Adam())
    X = np.array([[0.1, 0.2], [0.2, 0.3], [-0.1, 0.4], [0.4, -0.2]])
    y = np.array([[1.0], [0.0], [1.0], [0.0]])
    monitor = LiveMonitor(
        source="none",
        env=False,
        auto_init=False,
        every=1,
        stream=io.StringIO(),
    )

    model.fit(X, y, epochs=1, batch_size=2, print_every=0, callbacks=[monitor])

    snapshot = monitor.latest_snapshot
    assert snapshot is not None
    assert snapshot.run_id
    assert snapshot.stage == "epoch_end"
    assert snapshot.input_stats is not None
    assert snapshot.target_stats is not None
    assert snapshot.training_metrics["loss"] >= 0.0
    assert snapshot.learning_rate > 0.0
    assert snapshot.layers
    assert snapshot.layers[0].parameters
    assert snapshot.layers[0].parameters[0].gradient is not None
    assert snapshot.layers[0].parameters[0].update is not None
    assert snapshot.layers[0].parameters[0].optimizer_state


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



def _regression_model(optimizer):
    from vanillanets.activations import Linear
    from vanillanets.losses import MeanSquaredError

    model = Model(seed=4)
    model.add(DenseLayer(2, 1, seed=7))
    model.add(Linear())
    model.set(loss=MeanSquaredError(), optimizer=optimizer)
    return model


def _monitor_config(profile="learning", **observations):
    return MonitoringConfig.load(
        source="none", env=False,
        overrides={"monitor": {"profile": profile, "observations": observations}},
    )


def test_fit_monitor_shortcut_uses_config_and_rejects_duplicates(monkeypatch):
    monitor = LiveMonitor(config=_monitor_config(), stream=io.StringIO())
    monkeypatch.setattr(LiveMonitor, "from_config", lambda: monitor)
    model = _regression_model(Adam())
    X = np.ones((4, 2))
    history = model.fit(X, X[:, :1], batch_size=2, monitor=True, validation_data=(X, X[:, :1]))
    assert monitor.summary.completed_steps == 2
    assert history.val_loss[0] is not None
    assert monitor.stream.getvalue().count("VanillaNets  Completed") == 1
    with pytest.raises(ValueError, match="both"):
        model.fit(X, X[:, :1], monitor=True, callbacks=[monitor])
    with pytest.raises(TypeError, match="LiveMonitor"):
        model.fit(X, X[:, :1], monitor="yes")


def test_efficient_profile_keeps_scalar_history_and_optimizer_state(monkeypatch):
    model = _regression_model(Adam())
    X = np.ones((52, 2))
    monitors = []

    def create_monitor(profile):
        monitor = LiveMonitor(profile=profile, source="none", env=False, render=False)
        monitors.append(monitor)
        return monitor

    monkeypatch.setattr(LiveMonitor, "from_config", create_monitor)
    model.fit(X, X[:, :1], batch_size=1, monitor="efficient")
    monitor, = monitors
    updates = [s for s in monitor.snapshots if s.stage == "update_end"]
    assert len(updates) == len(monitor.metric_history["loss"]) == 52
    assert [s.run_step for s in updates if s.layers] == [1, 50, 52]
    assert updates[49].layers[0].parameters[0].optimizer_state


def test_metric_series_interleaved_reads_preserve_bucket_representatives():
    from vanillanets.monitoring.history import MetricSeries

    series = MetricSeries(4)
    for step in range(1, 65):
        series.append({50: -9, 55: np.inf, 58: 12, 60: -np.inf}.get(step, 1))
        assert series.values()[-1][0] == step
    assert series.values()[-5:] == ((49, 1), (50, -9), (55, np.inf), (58, 12), (64, 1))


def test_fit_interactive_monitor_preserves_sampling_and_test_evaluation(monkeypatch):
    from unittest.mock import Mock

    model = _regression_model(Adam())
    X = np.ones((52, 2))
    test = (X[:3], X[:3, :1])
    evaluate = Mock(wraps=model.evaluate)
    monkeypatch.setattr(model, "evaluate", evaluate)
    monitor = LiveMonitor(profile="interactive", stream=io.StringIO(), source="none",
                          env=False, test_data=test, inspect_steps=(17,))
    model.fit(X, X[:, :1], batch_size=1, monitor=monitor)
    evaluate.assert_called_once_with(*test)
    assert monitor.stream.getvalue().count("Held-out test") == 1
    assert "Training step 17" in monitor.stream.getvalue()
    assert [s.run_step for s in monitor.snapshots if s.stage == "update_end" and s.layers] == [1, 50, 52]
    assert monitor.every == 5


def test_step_inspection_reports_clipped_gradient_and_preserves_training(monkeypatch):
    pytest.importorskip("rich")
    import re
    from vanillanets.callbacks import Callback
    from rich.console import Console
    from vanillanets.monitoring.renderers import FallbackRenderer, RichTerminalRenderer

    rich_stream = io.StringIO()
    rich_renderer = RichTerminalRenderer(rich_stream)
    rich_renderer._console = Console(file=rich_stream, width=120, color_system=None)
    plain_render = FallbackRenderer.show_inspection

    def render_both(renderer, report):
        rich_renderer.show_inspection(report)
        return plain_render(renderer, report)

    monkeypatch.setattr(FallbackRenderer, "show_inspection", render_both)

    class Clip(Callback):
        def on_update_begin(self, ctx):
            layer = ctx.model.layers[0]
            np.clip(layer.dweights, -0.0001, 0.0001, out=layer.dweights)
            if ctx.run_step == 2:
                self.index = np.unravel_index(np.abs(layer.dweights).argmax(), layer.weights.shape)
                self.before = float(layer.weights[self.index])
                self.gradient = float(layer.dweights[self.index])

        def on_update_end(self, ctx):
            if ctx.run_step == 2:
                self.after = float(ctx.model.layers[0].weights[self.index])

    stream = io.StringIO()
    monitor = LiveMonitor(config=_monitor_config(), stream=stream, inspect_steps=(2,))
    X = np.arange(12, dtype=float).reshape(6, 2) / 12
    plain, observed = _regression_model(Adam()), _regression_model(Adam())
    clip = Clip()
    baseline = plain.fit(X, X[:, :1], epochs=2, batch_size=2, print_every=0, callbacks=[Clip()])
    history = observed.fit(X, X[:, :1], epochs=2, batch_size=2, print_every=0, callbacks=[monitor, clip])
    assert history.step_loss == baseline.step_loss
    np.testing.assert_array_equal(plain.layers[0].weights, observed.layers[0].weights)
    report = stream.getvalue()
    assert report.count("Training step ") == 1 and "Training step 2" in report
    assert "Enter to continue" not in report
    assert f"batch gradient {clip.gradient:+.7g}" in report
    values = re.search(r"Before (\S+)  change (\S+)  after (\S+)", report)
    assert tuple(map(float, values.groups())) == pytest.approx((clip.before, clip.after - clip.before, clip.after))
    for reading in (f"weights[{clip.index[0]}, {clip.index[1]}]", f"batch gradient {clip.gradient:+.7g}",
                    values.group()):
        assert reading in report and reading in rich_stream.getvalue()


@pytest.mark.parametrize("kind", ["binary", "categorical", "regression"])
def test_inspector_contribution_uses_real_batch_derivative(kind, monkeypatch):
    from vanillanets import CategoricalCrossEntropy, MeanSquaredError, Softmax, Linear
    from vanillanets.monitoring.renderers import FallbackRenderer, InspectionAction

    cases = {
        "binary": (1, Sigmoid(), BinaryCrossEntropy()),
        "categorical": (2, Softmax(), CategoricalCrossEntropy()),
        "regression": (1, Linear(), MeanSquaredError()),
    }
    width, activation, loss = cases[kind]
    model = Model(seed=7)
    dense = DenseLayer(2, width, seed=2)
    model.add(dense)
    model.add(activation)
    model.set(loss=loss, optimizer=Adam())
    captured = []

    def collect(self, report, **kwargs):
        captured.append(report)
        return InspectionAction.CONTINUE

    monkeypatch.setattr(FallbackRenderer, "show_inspection", collect)
    monitor = LiveMonitor(config=_monitor_config(), stream=io.StringIO(), inspect_steps=(1,))
    X = np.array([[0., 0.], [2., 3.]])
    y = np.array([0, 1])
    if kind != "categorical":
        y = y[:, None]
    model.fit(X, y, shuffle=False, monitor=monitor, epochs=1, batch_size=2)
    report, = captured
    row, col = report.weight.coord
    grad = (model.softmax_classifier_output or activation).dinputs[:, col]
    assert report.gradient_terms == pytest.approx((X[0, row], grad[0]))
    assert report.weight.gradient == pytest.approx(X[:, row] @ grad)
    assert report.weight.gradient != 0
    assert "= 0." in report.gradient_trace()
    if kind == "regression":
        assert report.squared_error == pytest.approx(report.output_value ** 2)
    else:
        assert report.prediction.target == 0
        assert report.prediction.sample_loss == pytest.approx(-np.log(report.prediction.target_probability))


def test_panel_retries_final_frame_when_reader_holds_lock(monkeypatch, tmp_path):
    from pathlib import Path
    from vanillanets.monitoring.editor import EditorPanel
    from vanillanets.monitoring.presenters import RunSummary
    from types import SimpleNamespace

    panel = EditorPanel(tmp_path, _regression_model(Adam()), SimpleNamespace(
        latest_snapshot=None, latest_layers=[], findings=[]))
    replace = Path.replace
    attempts = []

    def busy_once(path, destination):
        attempts.append(path)
        if len(attempts) == 1:
            raise PermissionError("temporary read lock")
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", busy_once)
    panel.render(None, RunSummary("Completed", "1s", (), ()))
    assert len(attempts) == 2
    assert json.loads((tmp_path / "frame").read_text())["title"] == "Completed"


def test_live_notebook_keeps_selected_tab():
    from types import SimpleNamespace
    from vanillanets.monitoring.dashboard import _LiveTabs

    class Tabs:
        def __init__(self, children):
            self.children = children
            self.titles = [""] * len(children)
            self.selected_index = 0

        def get_title(self, i):
            return self.titles[i]

        def set_title(self, i, title):
            self.titles[i] = title

    views = [(name, "initial") for name in ("Overview", "Network", "Inspector", "Diagnostics")]
    class Box(tuple):
        def add_class(self, name):
            self.css_class = name

    live = _LiveTabs((SimpleNamespace, Tabs, Box), "start", views)
    live.tabs.selected_index = 2
    guide, inspector = live.tabs.children[2]
    views[2] = ("Inspector (2)", "Training step 80")
    live.update("running", views)
    assert live.tabs.selected_index == 2
    assert live.tabs.get_title(2) == "Inspector (2)"
    assert "Training step 80" in inspector.value
    assert live.tabs.children[2][0] is guide
    assert "How to read Inspector" in guide.value


def test_notebook_finish_updates_single_widget_in_place(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from vanillanets.monitoring.dashboard import Dashboard
    from vanillanets.monitoring.presenters import RunSummary

    display = Mock()
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(HTML=str, display=display))
    tabs = Mock()
    monkeypatch.setattr("vanillanets.monitoring.dashboard._widgets", lambda: True)
    monkeypatch.setattr("vanillanets.monitoring.dashboard._LiveTabs", lambda *args: tabs)
    dashboard = Dashboard(_regression_model(Adam()))
    dashboard.render(Mock(total_steps=0, health=[], loss_history=[], layer_rows=[], activation_note="",
                          observation_details=[], elapsed=None, eta=None, metric_rows=lambda: []))
    dashboard.finish(RunSummary("Completed", "1s", (), ()))
    display.assert_called_once_with(tabs.root)
    display.return_value.update.assert_not_called()
    tabs.update.assert_called_once()
    assert "Completed" in tabs.update.call_args.args[0]


def test_notebook_history_and_independent_displays(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    display = Mock()
    monkeypatch.setattr("vanillanets.monitoring.dashboard._widgets", lambda: None)
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: SimpleNamespace(kernel=True)))
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(HTML=str, display=display))
    monkeypatch.delenv("VANILLANETS_PANEL", raising=False)
    X = np.ones((4, 2))
    groups = set()
    for _ in range(2):
        monitor = LiveMonitor(config=_monitor_config(), inspect_steps=tuple(range(1, 27)), image_shape=(1, 2))
        _regression_model(Adam()).fit(X, X[:, :1], callbacks=[monitor], epochs=13, batch_size=2, print_every=0)
        markup = display.return_value.update.call_args.args[0]
        assert "Inspector (24)" in markup
        assert "Training step 2 " not in markup
        assert markup.index("Training step 26 ") < markup.index("Training step 3 ")
        assert "normalized preview" in markup and "Corrected moments" in markup
        assert "Target 1" in markup and "<script" not in markup
        groups.add(markup.split('name="')[1].split('"')[0])
    assert len(groups) == display.call_count == 2
    initial = display.call_args.args[0]
    assert all(name in initial for name in ("Overview", "Network", "Inspector", "Diagnostics"))


def test_notebook_axis_and_escaping():
    from vanillanets.monitoring.dashboard import chart, table
    assert "log scale" in chart("loss", [(1, 2), (2, .01)], [], 2)
    assert "log scale" not in chart("loss", [(1, 2), (2, 0)], [], 2)
    assert chart("loss", [(1, float("nan"))], [], 1) == ""
    assert "&lt;script&gt;" in table(["<script>"], [])


def test_dashboard_notebook_and_editor_agree(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    display = Mock()
    monkeypatch.setattr("vanillanets.monitoring.dashboard._widgets", lambda: None)
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: SimpleNamespace(kernel=True)))
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(HTML=str, display=display))
    monkeypatch.setenv("VANILLANETS_PANEL", str(tmp_path))
    model = _regression_model(Adam())
    X = np.ones((4, 2))
    monitor = LiveMonitor(config=_monitor_config(), inspect_steps=(2,))
    model.fit(X, X[:, :1], callbacks=[monitor], epochs=2, batch_size=2, print_every=0,
              validation_data=(X, X[:, :1]))
    display.assert_called_once()
    frame = json.loads((tmp_path / "frame").read_text(encoding="utf8"))
    markup = display.return_value.update.call_args.args[0]
    assert frame["title"] in markup and "Completed" in markup
    assert frame["inspections"][-1]["step"] == 2 and "Training step 2" in markup
    assert frame["network"][0]["count"] == 3
    assert frame["focused"]
    assert frame["inspections"][-1]["gradientTrace"] in markup
    assert "How this weight changed" in markup and "How to read Network" in markup
    assert frame["layers"][0]["activation"]["histogram"]
    assert frame["best"]["loss"][1] == min(v["loss"] for _, _, v in frame["epochs"])
    for label, readings in frame["rows"]:
        assert label in markup and all(value in markup for value in readings.values())


@pytest.mark.parametrize("linked", [False, True])
def test_terminal_navigation(monkeypatch, tmp_path, linked):
    pytest.importorskip("rich")
    import json
    import sys
    from functools import partial
    from rich.console import Console
    from vanillanets.monitoring.keys import TerminalKeys

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr("rich.console.Console", partial(Console, force_terminal=True,
                                                       legacy_windows=False, color_system=None))
    keys = iter(["f", "b", "w", "g", "d", "n", "\x1b", ""])
    monkeypatch.delenv("VANILLANETS_PANEL", raising=False)
    if linked:
        monkeypatch.setenv("VANILLANETS_PANEL", str(tmp_path))
    paused_steps = []

    def read_key(self, wait=False):
        if wait and linked:
            frame = json.loads((tmp_path / "frame").read_text(encoding="utf8"))
            assert frame["paused"] and frame["resumeKey"] == "Space"
            assert frame["step"] == frame["inspections"][-1]["step"]
            paused_steps.append(frame["step"])
        return next(keys)

    monkeypatch.setattr(TerminalKeys, "start", lambda self: setattr(self, "fd", 1))
    monkeypatch.setattr(TerminalKeys, "read", read_key)
    model = _regression_model(Adam())
    X = np.ones((3, 2))
    model.fit(X, X[:, :1], callbacks=[LiveMonitor(config=_monitor_config())],
              epochs=1, batch_size=1, print_every=0)
    if linked:
        assert paused_steps == [1, 1, 1, 1, 1, 2]
        final = json.loads((tmp_path / "frame").read_text(encoding="utf8"))
        assert not final["paused"] and final["step"] == 3
        assert final["rows"][0][1]["Loss"] in stream.getvalue()
        assert any(f["code"] == "large_parameter_update" for f in final["findings"])
    else:
        assert "Large parameter update" in stream.getvalue()
    for label in ("First output", "Input gradient RMS", "Corrected moments", "Loss trend",
                  "Training step 2", "Completed"):
        assert label in stream.getvalue()


def test_run_timing_separates_pause_and_delay(monkeypatch, tmp_path):
    import json
    import sys
    import time
    from vanillanets.callbacks import Callback

    clock = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])

    class Terminal(io.StringIO):
        def isatty(self):
            return True

        def readline(self):
            clock[0] += 30
            return "\n"

    class Delay(Callback):
        def on_update_end(self, ctx):
            clock[0] += 0.25
            ctx.delay_seconds += 0.25

    monkeypatch.setattr(sys, "stdin", Terminal())
    path = tmp_path / "timing.jsonl"
    monitor = LiveMonitor(config=_monitor_config(), inspect_steps=(1,), stream=Terminal(), record_to=path)
    model = _regression_model(Adam())
    X = np.ones((3, 2))
    model.fit(X, X[:, :1], epochs=1, batch_size=1, print_every=0, callbacks=[monitor, Delay()])
    summary = monitor.summary
    assert summary.duration_seconds == 30.75
    assert summary.paused_seconds == 30
    assert summary.delay_seconds == 0.75
    assert summary.monitoring_seconds == summary.training_seconds == 0
    assert monitor.snapshot_at(2).timing["eta_seconds"] == pytest.approx(0.125)
    assert json.loads(path.read_text().splitlines()[-1])["paused_seconds"] == 30


def test_interactive_inspection_enter_then_skip(monkeypatch):
    import sys

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    monkeypatch.setattr(sys, "stdin", Terminal("\ns\n"))
    monitor = LiveMonitor(config=_monitor_config(), stream=stream, inspect_steps=(2, 3, 4))
    model = _regression_model(Adam())
    X = np.ones((4, 2))
    model.fit(X, X[:, :1], batch_size=1, epochs=1, print_every=0, callbacks=[monitor])
    transcript = stream.getvalue()
    assert "Training step 1" in transcript and "Training step 2" in transcript
    assert "Training step 3" in transcript and "Training step 4" not in transcript
    assert "Corrected moments" in transcript
    assert monitor.summary.completed_steps == 4


@pytest.mark.parametrize("method", ["adam", "momentum"])
def test_sampled_updates_match_actual_optimizer_changes(method):
    from vanillanets.callbacks import Callback
    from vanillanets.optimizers import SGD

    optimizer = Adam() if method == "adam" else SGD(momentum=0.9)
    model = _regression_model(optimizer)
    config = _monitor_config("debug", layer_every=3, update_every=4, history_size=20)
    monitor = LiveMonitor(config=config, render=False)

    class Capture(Callback):
        def on_update_begin(self, ctx):
            self.before = model.layers[0].weights.copy()

        def on_update_end(self, ctx):
            snapshot = monitor.latest_snapshot
            if not snapshot.layers:
                return
            layer = snapshot.layers[0]
            param = layer.parameters[0]
            assert layer.observation_step == ctx.step
            assert param.gradient.rms == pytest.approx(np.sqrt(np.mean(model.layers[0].dweights ** 2)))
            assert param.parameter.mean == pytest.approx(np.mean(model.layers[0].weights))
            assert snapshot.prediction_stats.mean == pytest.approx(np.mean(ctx.logs["output"]))
            if param.update is not None:
                delta = model.layers[0].weights - self.before
                assert param.update.l2_norm == pytest.approx(np.linalg.norm(delta))
                assert param.pre_update_norm == pytest.approx(np.linalg.norm(self.before))
                assert param.update_to_parameter_ratio == pytest.approx(
                    np.linalg.norm(delta) / (np.linalg.norm(self.before) + 1e-12)
                )
                assert param.optimizer_state

    X = np.arange(12, dtype=float).reshape(6, 2) / 12
    y = X[:, :1]
    model.fit(X, y, epochs=1, batch_size=2, print_every=0)
    model.fit(X, y, epochs=2, batch_size=2, print_every=0, callbacks=[Capture(), monitor])

    steps = [s for s in monitor.snapshots if s.stage == "update_end"]
    assert [s.global_step for s in steps if s.layers] == [4, 6, 7, 9]
    assert [s.run_step for s in steps] == list(range(1, 7))
    assert steps[1].layers == () and steps[1].prediction_stats is None
    assert steps[-1].timing["backward_seconds"] >= 0
    assert monitor.summary.completed_steps == 6
    assert monitor.summary.completed_epochs == 2
    assert monitor.latest_layers[0].observation_step == 9
    with pytest.raises(TypeError):
        steps[-1].training_metrics["loss"] = 100


@pytest.mark.parametrize("profile", ["basic", "learning", "debug"])
def test_monitoring_profiles_preserve_training_results(profile):
    X = np.arange(20, dtype=float).reshape(10, 2) / 18
    y = X[:, :1]
    plain = _regression_model(Adam())
    observed = _regression_model(Adam())
    monitor = LiveMonitor(config=_monitor_config(profile, histogram_bins=8), render=False)
    plain.fit(X, y, epochs=3, batch_size=3, shuffle=True, print_every=0)
    observed.fit(X, y, epochs=3, batch_size=3, shuffle=True, print_every=0, callbacks=[monitor])
    np.testing.assert_array_equal(plain.predict(X), observed.predict(X))
    np.testing.assert_array_equal(plain.layers[0].weights, observed.layers[0].weights)
    assert bool(monitor.latest_layers) == (profile != "basic")
    if monitor.latest_layers:
        counts = monitor.latest_layers[0].activation.histogram[1]
        assert sum(counts) == 1


@pytest.mark.parametrize("interactive", [False, True])
def test_completion_metrics_render_once_after_validation(interactive):
    class Output(io.StringIO):
        def isatty(self):
            return interactive

    model = _regression_model(Adam())
    calls = []
    X = np.ones((3, 2))

    def held_out(trained_model):
        calls.append(trained_model)
        loss, _ = trained_model.evaluate(X, X[:, :1])
        return {"Held-out test": {"loss": loss, "accuracy": 0.875}}

    stream = Output()
    monitor = LiveMonitor.from_config(source="none", env=False, stream=stream,
                                      completion_metrics=held_out)
    model.fit(X, X[:, :1], callbacks=[monitor], epochs=2, print_every=0,
              validation_data=(X, X[:, :1]))
    assert calls == [model]
    final = stream.getvalue().rsplit("Completed", 1)[-1]
    assert final.index("Training") < final.index("Validation") < final.index("Held-out test")
    assert "87.50%" in final


@pytest.mark.parametrize("status", ["failed", "interrupted", "stopped"])
def test_run_status_and_recording_flush_after_callback_termination(tmp_path, status):
    import json

    from vanillanets.callbacks import Callback

    class Terminate(Callback):
        def on_forward_end(self, ctx):
            if status == "failed":
                raise ValueError("training error")
            if status == "interrupted":
                raise KeyboardInterrupt
            ctx.stop_training = True

        def on_train_end(self, ctx):
            if status == "failed":
                raise RuntimeError("cleanup error")

    model = _regression_model(Adam())
    stream = io.StringIO()
    path = tmp_path / "run.jsonl"
    completion_calls = []
    monitor = LiveMonitor(config=_monitor_config(), stream=stream, record_to=path,
                          completion_metrics=completion_calls.append)
    X = np.array([[1., 1.], [2., 1.]])
    kwargs = dict(callbacks=[monitor, Terminate()], batch_size=1, epochs=2, print_every=0)
    if status == "stopped":
        model.fit(X, X[:, :1], **kwargs)
        assert monitor.summary.completed_steps == 1
        assert monitor.summary.completed_epochs == 0
    else:
        expected = ValueError if status == "failed" else KeyboardInterrupt
        with pytest.raises(expected):
            model.fit(X, X[:, :1], **kwargs)
        assert monitor.summary.completed_steps == 0
        assert monitor.summary.incomplete_step.prediction_stats is not None
        assert monitor.summary.last_stage == "forward_end"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[-1]["stage"] == "train_end"
    assert records[-1]["status"] == status
    assert completion_calls == []
    assert status.capitalize() in stream.getvalue()


def test_nonfinite_inputs_are_reported_even_when_forward_or_loss_cannot_finish():
    monitor = LiveMonitor(config=_monitor_config("basic"), render=False)
    model = _regression_model(Adam())
    with pytest.raises(ValueError, match="finite"):
        model.fit(np.array([[np.nan, 1.0]]), np.zeros((1, 1)), callbacks=[monitor], print_every=0)
    assert monitor.summary.status == "failed"
    assert {f.code for f in monitor.findings} >= {"non_finite_input", "non_finite_activation"}
    assert monitor.findings[0].stage == "forward_begin"


def test_metric_history_retains_spikes_and_uses_planned_step_positions():
    from vanillanets.monitoring.history import MetricSeries
    from vanillanets.monitoring.presenters import loss_chart

    for step in (1, 10, 500, 1000):
        chart, _ = loss_chart([(step, 0.3)], 1000, 101, ascii_only=True)
        column = (step - 1) * 100 // 999
        assert chart[:column] == " " * column
        assert chart[column] != " "
        assert chart[column + 1:] == " " * (100 - column)

    series = MetricSeries(8)
    for step in range(1, 1001):
        value = {31: 100., 422: -98., 523: np.nan}.get(step, 0.1)
        series.append(value)
    points = dict(series.values())
    assert len(points) <= 40
    assert points[1] == points[1000] == 0.1
    assert points[31] == 100. and points[422] == -98.
    assert np.isnan(points[523])
    for width in (1, 16, 80):
        chart, bounds = loss_chart(series.values(), 1000, width)
        assert len(chart) == width and "!" in chart
        assert "min -98 max 100" in bounds
    assert loss_chart([(5, 1.), (10, 1.)], 0, 5, ascii_only=True)[0] == ":   :"
    assert loss_chart([None, 1.], 2, 4, ascii_only=True)[0] == "   :"


def test_long_run_retains_configured_history_independently_of_rendering():
    config = _monitor_config(history_size=8, validation_every=2)
    monitor = LiveMonitor(config=config, render=False)
    model = _regression_model(Adam(learning_rate=0.001))
    X = np.ones((60, 2))
    y = X[:, :1]
    model.fit(X, y, batch_size=1, epochs=18, print_every=0, callbacks=[monitor],
              validation_data=(X, y))
    assert len(monitor.snapshots) == 8
    assert monitor.snapshot_at(1) is None
    assert monitor.summary.completed_steps == 1080
    assert monitor.latest_layers[0].observation_step == 1080
    assert [step for step, _ in monitor.metric_history["val_loss"]] == list(range(120, 1081, 120))


def test_tensor_rms_stays_finite_when_l2_exceeds_float_range():
    stats = tensor_stats(np.array([1.5e308, -1.5e308]))
    assert stats.rms == pytest.approx(1.5e308)
    assert stats.mean == 0
    assert stats.std == pytest.approx(1.5e308)


def test_sum_loss_aggregation_accounts_for_partial_batches():
    from vanillanets.losses import MeanSquaredError
    from vanillanets.optimizers import SGD

    class SumLoss(MeanSquaredError):
        reduction = "sum"

        def calculate(self, output, y):
            return np.sum(self.forward(output, y))

    model = _regression_model(SGD(learning_rate=0))
    model.set(loss=SumLoss(), optimizer=SGD(learning_rate=0))
    X = np.arange(10, dtype=float).reshape(5, 2) / 10
    y = np.ones((5, 1))
    expected = np.mean((model.predict(X) - y) ** 2)
    monitor = LiveMonitor(config=_monitor_config(), render=False)
    model.fit(X, y, epochs=1, batch_size=3, print_every=0, callbacks=[monitor],
              validation_data=(X, y))
    assert monitor.snapshot_at(1).loss_reduction == "sum"
    assert monitor.latest_snapshot.loss_reduction == "sample_mean"
    assert monitor.latest_snapshot.training_metrics["loss"] == pytest.approx(expected)
    assert monitor.latest_snapshot.validation_metrics["loss"] == pytest.approx(expected)



def test_relu_persistence_tracks_the_same_units_across_batches():
    from vanillanets import ReLU
    from vanillanets.losses import MeanSquaredError
    from vanillanets.optimizers import SGD

    config = MonitoringConfig.load(source="none", env=False, overrides={"monitor": {
        "profile": "learning", "observations": {"layer_every": 1},
        "diagnostics": {"persistence_steps": 2, "dead_relu_threshold": 0.5},
    }})
    monitor = LiveMonitor(config=config, render=False)
    model = Model(seed=1)
    model.add(ReLU())
    model.add(DenseLayer(2, 1, seed=2))
    model.set(loss=MeanSquaredError(), optimizer=SGD(learning_rate=0))
    X = np.array([[-1., 1.], [1., -1.], [1., -1.], [1., -1.]])
    model.fit(X, np.zeros((4, 1)), batch_size=1, callbacks=[monitor], print_every=0)

    snapshots = [monitor.snapshot_at(step) for step in range(1, 5)]
    assert snapshots[1].layers[0].activation_specific["inactive_fraction"] == 0.5
    assert snapshots[1].layers[0].activation_specific["persistently_inactive_fraction"] == 0.0
    assert snapshots[2].layers[0].activation_specific["persistently_inactive_fraction"] == 0.5
    assert not any(f.code == "persistent_inactive_neurons" for f in snapshots[1].findings)
    assert any(f.code == "persistent_inactive_neurons" for f in snapshots[2].findings)
    finding = next(f for f in monitor.findings if f.code == "persistent_inactive_neurons")
    assert (finding.first_step, finding.step, finding.occurrences) == (3, 4, 2)


def test_diagnostics_distinguish_gradient_flow_saturation_and_loss_convergence():
    from dataclasses import replace

    layer = LayerSnapshot("0:Sigmoid", 0, "Sigmoid 01", "Sigmoid", (1,), (1,),
                          tensor_stats([1.]), tensor_stats([1e-10]), (),
                          {"saturated_fraction": 1.0}, 1)
    final = replace(layer, layer_id="1:DenseLayer", index=1, activation_specific={},
                    activation_gradient=tensor_stats([2000.]))
    snapshot = TrainingSnapshot("test", 1, 1, 1, 30, "update_end", {"loss": 0.5}, {},
                                0.01, {}, None, None, (layer, final), ())
    analyzer = DiagnosticAnalyzer(persistence_steps=2)
    assert {f.code for f in analyzer.analyze(snapshot)} == {"exploding_gradient"}
    later = replace(snapshot, global_step=2, layers=tuple(
        replace(item, observation_step=2) for item in snapshot.layers
    ))
    assert {f.code for f in analyzer.analyze(later)} == {
        "exploding_gradient", "weak_gradient_flow", "saturated_activation",
    }
    analyzer.observe_loss(later)
    spike = replace(later, global_step=3, training_metrics={"loss": 10.0}, layers=())
    assert [f.code for f in analyzer.analyze(spike, trend=analyzer.observe_loss(spike))] == ["loss_spike"]

    codes = []
    for epoch, (training, validation) in enumerate(((3., 3.), (2., 4.), (1., 5.), (1., None), (1., None)), 1):
        current = replace(snapshot, stage="epoch_end", epoch=epoch, global_step=epoch,
                          layers=(), training_metrics={"loss": training},
                          validation_metrics={} if validation is None else {"loss": validation})
        codes.extend(f.code for f in analyzer.analyze(current, trend=analyzer.observe_loss(current)))
    assert codes == ["potential_overfitting", "stalled_convergence"]


@pytest.mark.parametrize("width,height", [(35, 9), (76, 24), (125, 36)])
def test_rich_renderer_fits_monochrome_terminals(width, height):
    pytest.importorskip("rich")
    from rich.console import Console
    from vanillanets.monitoring.renderers import RichTerminalRenderer

    config = _monitor_config("debug")
    model = _regression_model(Adam())
    monitor = LiveMonitor(config=config, render=False)
    X = np.ones((3, 2))
    model.fit(X, X[:, :1], batch_size=1, callbacks=[monitor], print_every=0)
    snapshot = monitor.latest_snapshot
    event = MonitorEvent("epoch", 1, 3, 3, 3, 1, {"loss": 0.1}, [])
    presentation = MonitorPresenter().present(
        event, config, monitor.metric_history["loss"], total_steps=3, run_step=3,
        snapshot=snapshot, layers=monitor.latest_layers, started_at=None,
    )
    output = io.StringIO()
    renderer = RichTerminalRenderer(output)
    renderer._console = Console(file=output, force_terminal=False, width=width, height=height,
                                color_system=None)
    renderer._console.print(renderer.render_panel(presentation))
    result = output.getvalue()
    assert "VanillaNets" in result and "Loss" in result and "\x1b" not in result
    assert all(len(line) <= width for line in result.splitlines())
    if height >= 24:
        assert "Sampled step 3" in result and "Input grad RMS" in result


def test_raw_recording_can_cap_snapshot_count_and_tensor_bytes():
    from vanillanets.monitors import TrainingRecorder

    model = _regression_model(Adam())
    X = np.ones((3, 2))
    recorder = TrainingRecorder(max_snapshots=3, max_bytes=100)
    model.fit(X, X[:, :1], batch_size=1, callbacks=[recorder], print_every=0)
    assert len(recorder.snapshots) == 1
    assert recorder.retained_bytes == 96


def test_training_context_preserves_positional_logs_and_stop_flag():
    logs = {"loss": 0.25}
    ctx = TrainingContext(None, 2, 5, None, 1, 3, 4, 12, logs, True)
    assert ctx.logs is logs
    assert ctx.stop_training
    assert ctx.run_id == "" and ctx.stage == "idle"


def test_rich_monitor_keeps_accuracy_and_latest_validation_visible():
    pytest.importorskip("rich")
    from rich.console import Console
    from vanillanets.monitoring.renderers import RichTerminalRenderer

    event = MonitorEvent("step", 6, 59, 79, 454, 12, {
        "loss": 0.0195781, "accuracy": 0.9375, "lr": 0.004,
    }, [])
    presentation = MonitorPresenter().present(
        event, _monitor_config("interactive"), ((1, 2.3), (454, 0.0195781)), started_at=None,
        run_step=454, total_steps=948,
        last_validation=(5, {"val_loss": 0.158, "val_accuracy": 0.965}),
        metric_history={"accuracy": ((1, 0.25), (454, 0.9375)), "val_loss": ((395, 0.158),),
                        "val_accuracy": ((395, 0.965),)},
    )
    output = io.StringIO()
    renderer = RichTerminalRenderer(output)
    renderer._console = Console(file=output, width=80, height=25, color_system=None)
    renderer._console.print(renderer.render_panel(presentation))
    lines = output.getvalue().splitlines()
    assert any(all(label in line for label in ("Metrics", "Loss", "Accuracy", "Learning rate"))
               for line in lines)
    assert any(line.startswith("Batch") and "93.75%" in line and "0.004" in line for line in lines)
    assert any(line.startswith("Validation (epoch 5)") and "96.50%" in line for line in lines)
    assert any(line.strip() == "Loss trend (log)" for line in lines)
    assert any(line.strip() == "Accuracy" for line in lines)
    assert any("100%│" in line for line in lines)
    assert any("○ Validation (per epoch)" in line for line in lines)

    output.seek(0)
    output.truncate()
    renderer.finish(("VanillaNets  Completed",), presentation=presentation)
    final = output.getvalue()
    assert final.index("Loss trend (log)") < final.index("VanillaNets  Completed")

    from dataclasses import replace
    focused = replace(presentation, focused=True, activation_note="ReLU sample at step 450")
    output.seek(0)
    output.truncate()
    renderer._console.print(renderer.render_panel(focused))
    preview = output.getvalue()
    assert "ReLU sample at step 450" in preview and "96.50%" in preview
    assert "100%│" not in preview
    renderer.finish(("Completed",), presentation=focused)
    assert "100%│" in output.getvalue()


def test_line_plot_preserves_planned_axis_and_validation_observation_positions():
    from vanillanets.monitoring.trends import metric_plot

    plot = metric_plot(((1, 0.25), (3, 1.0), (5, 0.75)), ((3, 0.7),), 9, 9, 5, accuracy=True)
    assert plot.values == ("100%", "", "50%", "", "0%")
    assert plot.steps == "1   5   9"
    assert plot.rows[1][2] == "○"
    assert all(row[5:] == "    " for row in plot.rows)
    assert any(0x2800 < ord(char) < 0x2900 for row in plot.rows for char in row)

    overlap = metric_plot(((1, 1.0), (9, 1.0)), ((3, 1.0),), 9, 9, 5, accuracy=True)
    assert (0, 2) in overlap.validation_overlap
    assert "○" not in overlap.rows[0]


def test_chart_series_smooths_each_batch_before_compacting():
    from vanillanets.monitoring.history import MetricSeries

    display = MetricSeries(16, smoothing_window=3)
    raw = MetricSeries(16)
    for step, value in enumerate((1.0, 3.0, 1.0), 1):
        display.append(value, step=step)
        raw.append(value, step=step)
    assert display.values() == ((1, 1.0), (2, 2.0), (3, 1.5))
    assert raw.values() == ((1, 1.0), (2, 3.0), (3, 1.0))


def test_small_loss_spike_respects_absolute_threshold():
    from dataclasses import replace

    batch = TrainingSnapshot("test", 1, 1, 1, 30, "update_end", {"loss": 1e-7}, {},
                             0.01, {}, None, None, (), ())
    analyzer = DiagnosticAnalyzer()
    analyzer.observe_loss(batch)
    small = replace(batch, global_step=2, training_metrics={"loss": 9e-6})
    assert analyzer.analyze(small, trend=analyzer.observe_loss(small)) == ()
    large = replace(batch, global_step=3, training_metrics={"loss": 0.01})
    assert [finding.code for finding in analyzer.analyze(large, trend=analyzer.observe_loss(large))] == [
        "loss_spike",
    ]


def test_confident_binary_predictions_keep_saturation_stats_without_warning():
    from vanillanets.optimizers import SGD

    model = Model()
    dense = DenseLayer(2, 1)
    model.add(dense)
    model.add(Sigmoid())
    model.set(loss=BinaryCrossEntropy(), optimizer=SGD(learning_rate=0))
    dense.weights[:] = 10
    monitor = LiveMonitor(config=_monitor_config("debug", layer_every=1), render=False)
    model.fit(np.ones((32, 2)), np.ones((32, 1)), batch_size=1, print_every=0, callbacks=[monitor])

    assert monitor.latest_layers[-1].activation_specific["saturated_fraction"] == 1.0
    assert "saturated_activation" not in {finding.code for finding in monitor.findings}
