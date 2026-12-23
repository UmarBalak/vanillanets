"""Training callbacks, context, and history tracking."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrainingContext:
    """Mutable state passed to callback hooks during ``Model.fit``."""

    model: Any
    epoch: int = 0
    step: int = 0
    batch: Optional[Tuple[Any, Any]] = None
    batch_index: int = 0
    batches_per_epoch: int = 0
    total_epochs: int = 0
    total_steps: int = 0
    logs: Dict[str, Any] = field(default_factory=dict)
    stop_training: bool = False
    run_id: str = ""
    stage: str = "idle"
    run_step: int = 0
    completed_steps: int = 0
    completed_epochs: int = 0
    status: str = "running"
    last_stage: Optional[str] = None
    timing: Dict[str, float] = field(default_factory=dict)
    delay_seconds: float = 0.0


class Callback:
    """Base class for training lifecycle callbacks.

    Set ``needs_validation = True`` on a subclass to request validation every
    epoch instead of only on print epochs.
    """

    needs_validation = False
    needs_stage_timing = False
    observes_training = False

    def on_forward_begin(self, ctx: TrainingContext):
        pass

    def on_train_begin(self, ctx: TrainingContext):
        pass

    def on_train_end(self, ctx: TrainingContext):
        pass

    def on_epoch_begin(self, ctx: TrainingContext):
        pass

    def on_epoch_end(self, ctx: TrainingContext):
        pass

    def on_forward_end(self, ctx: TrainingContext):
        pass

    def on_loss_end(self, ctx: TrainingContext):
        pass

    def on_backward_end(self, ctx: TrainingContext):
        pass

    def on_update_begin(self, ctx: TrainingContext):
        pass

    def on_update_end(self, ctx: TrainingContext):
        pass


class History:
    """Epoch- and step-level training records returned by ``Model.fit``.

    All fields convert to JSON-serializable Python types via :meth:`to_dict`.
    """

    def __init__(self, metric_names: Optional[List[str]] = None, config: Optional[Dict[str, Any]] = None):
        names = list(metric_names or ())
        self.epochs: List[int] = []
        self.loss: List[float] = []
        self.metrics: Dict[str, List[float]] = {name: [] for name in names}
        self.lr: List[float] = []
        self.val_loss: List[Optional[float]] = []
        self.val_metrics: Dict[str, List[Optional[float]]] = {name: [] for name in names}

        self.steps: List[int] = []
        self.step_loss: List[float] = []
        self.step_metrics: Dict[str, List[float]] = {name: [] for name in names}
        self.step_lr: List[float] = []

        self.elapsed_seconds: float = 0.0
        self.config: Dict[str, Any] = dict(config or {})

    def record_step(self, step: int, loss: float, metrics: Dict[str, float], lr: float):
        self.steps.append(int(step))
        self.step_loss.append(float(loss))
        self.step_lr.append(float(lr))
        for name, value in metrics.items():
            self.step_metrics.setdefault(name, []).append(float(value))

    def record_epoch(
        self,
        epoch: int,
        loss: float,
        metrics: Dict[str, float],
        lr: float,
        val_loss: Optional[float] = None,
        val_metrics: Optional[Dict[str, float]] = None,
    ):
        self.epochs.append(int(epoch))
        self.loss.append(float(loss))
        self.lr.append(float(lr))
        for name, value in metrics.items():
            self.metrics.setdefault(name, []).append(float(value))

        self.val_loss.append(None if val_loss is None else float(val_loss))
        if val_metrics is None:
            for name in self.val_metrics:
                self.val_metrics[name].append(None)
        else:
            for name in self.val_metrics:
                val = val_metrics.get(name)
                self.val_metrics[name].append(None if val is None else float(val))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the training history."""
        return {
            "epochs": list(self.epochs),
            "loss": list(self.loss),
            "metrics": {name: list(vals) for name, vals in self.metrics.items()},
            "lr": list(self.lr),
            "val_loss": list(self.val_loss),
            "val_metrics": {name: list(vals) for name, vals in self.val_metrics.items()},
            "steps": list(self.steps),
            "step_loss": list(self.step_loss),
            "step_metrics": {name: list(vals) for name, vals in self.step_metrics.items()},
            "step_lr": list(self.step_lr),
            "elapsed_seconds": float(self.elapsed_seconds),
            "config": dict(self.config),
        }


class _PrintCallback(Callback):
    """Default console logger used by ``Model.fit``.

    Printed training metrics are computed before the parameter update.
    """

    def __init__(self, print_every: int):
        self.print_every = print_every

    def on_epoch_end(self, ctx: TrainingContext):
        if not self.print_every or ctx.epoch % self.print_every:
            return

        logs = ctx.logs
        metric_names = ctx.model.metrics.keys()
        metric_str = ", ".join(
            f"{name}: {logs[name]:.3f}" for name in metric_names if name in logs
        )
        line = f"epoch: {ctx.epoch}"
        if metric_str:
            line += f", {metric_str}"
        line += f", loss: {logs['loss']:.3f}"
        line += f", lr: {logs['lr']:.6f}"

        if "val_loss" in logs and logs["val_loss"] is not None:
            val_metric_str = ", ".join(
                f"val_{name}: {logs[f'val_{name}']:.3f}"
                for name in metric_names
                if f"val_{name}" in logs and logs[f"val_{name}"] is not None
            )
            line += f", val_loss: {logs['val_loss']:.3f}"
            if val_metric_str:
                line += f", {val_metric_str}"

        print(line)


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving."""

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "auto",
        restore_best_weights: bool = False,
    ):
        if mode not in ("auto", "min", "max"):
            raise ValueError("mode must be 'auto', 'min', or 'max'")
        self.monitor = monitor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        self.needs_validation = monitor.startswith("val_")
        self.best: Optional[float] = None
        self.wait: int = 0
        self.best_weights: Optional[List[Dict[str, Any]]] = None
        self.stopped_epoch: Optional[int] = None

    def _is_better(self, current: float, best: float) -> bool:
        use_min = (
            self.mode == "min"
            if self.mode != "auto"
            else ("loss" in self.monitor or "mae" in self.monitor or "rmse" in self.monitor)
        )
        if use_min:
            return current < best - self.min_delta
        return current > best + self.min_delta

    def on_train_begin(self, ctx: TrainingContext):
        self.best = None
        self.wait = 0
        self.best_weights = None
        self.stopped_epoch = None

    def on_epoch_end(self, ctx: TrainingContext):
        current = ctx.logs.get(self.monitor)
        if current is None:
            return
        current = float(current)
        if self.best is None or self._is_better(current, self.best):
            self.best = current
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = ctx.model.snapshot()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = ctx.epoch
                ctx.stop_training = True
                if self.restore_best_weights and self.best_weights is not None:
                    trainable = [l for l in ctx.model.layers if hasattr(l, "weights")]
                    for layer, saved in zip(trainable, self.best_weights):
                        layer.weights = saved["weights"].copy()
                        layer.biases = saved["biases"].copy()


class LearningRateScheduler(Callback):
    """Update optimizer learning rate at the beginning of each epoch."""

    def __init__(self, schedule):
        if not callable(schedule):
            raise TypeError("schedule must be callable: (epoch, lr) -> new_lr")
        self.schedule = schedule

    def on_epoch_begin(self, ctx: TrainingContext):
        opt = ctx.model.optimizer
        new_lr = float(self.schedule(ctx.epoch, float(opt.learning_rate)))
        opt.learning_rate = new_lr
        opt.current_learning_rate = new_lr


class Checkpoint(Callback):
    """Save model checkpoints during training using ``model.save``."""

    def __init__(
        self,
        path: str,
        monitor: str = "val_loss",
        save_best_only: bool = False,
        mode: str = "auto",
    ):
        if mode not in ("auto", "min", "max"):
            raise ValueError("mode must be 'auto', 'min', or 'max'")
        self.path = str(path)
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.needs_validation = bool(save_best_only and monitor.startswith("val_"))
        self.best: Optional[float] = None
        self.saved_epochs: List[int] = []

    def _is_better(self, current: float, best: float) -> bool:
        use_min = (
            self.mode == "min"
            if self.mode != "auto"
            else ("loss" in self.monitor or "mae" in self.monitor or "rmse" in self.monitor)
        )
        return current < best if use_min else current > best

    def on_epoch_end(self, ctx: TrainingContext):
        if not self.save_best_only:
            ctx.model.save(self.path)
            self.saved_epochs.append(ctx.epoch)
            return

        current = ctx.logs.get(self.monitor)
        if current is None:
            return
        current = float(current)
        if self.best is None or self._is_better(current, self.best):
            self.best = current
            ctx.model.save(self.path)
            self.saved_epochs.append(ctx.epoch)
