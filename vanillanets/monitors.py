"""Training monitors for snapshots, layer statistics, and health checks."""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from vanillanets.activations import ReLU, Sigmoid, Tanh
from vanillanets.callbacks import Callback, TrainingContext


class TrainingRecorder(Callback):
    """Record copied weights, biases, gradients, and optimizer state per step.

    All recorded arrays are independent copies so later updates do not mutate
    previously saved snapshots. Set ``max_bytes`` to cap retained NumPy data.
    """

    def __init__(
        self,
        every: int = 1,
        layers: Optional[List[int]] = None,
        max_snapshots: Optional[int] = None,
        *,
        max_bytes: Optional[int] = None,
    ):
        if every < 1:
            raise ValueError("every must be >= 1")
        if max_snapshots is not None and max_snapshots < 1:
            raise ValueError("max_snapshots must be >= 1 or None")
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise ValueError("max_bytes must be a positive integer or None")
        self.every = int(every)
        self.layer_indices = None if layers is None else list(layers)
        self.max_snapshots = max_snapshots
        self.max_bytes = max_bytes
        self.retained_bytes = 0
        self.snapshots: List[Dict[str, Any]] = []

    def _target_indices(self, model) -> List[int]:
        if self.layer_indices is not None:
            return [i for i in self.layer_indices if hasattr(model.layers[i], "weights")]
        return [i for i, layer in enumerate(model.layers) if hasattr(layer, "weights")]

    def on_update_end(self, ctx: TrainingContext):
        if ctx.step % self.every != 0:
            return
        if self.max_snapshots is not None and len(self.snapshots) >= self.max_snapshots:
            return

        opt = ctx.model.optimizer
        indices = self._target_indices(ctx.model)
        if self.max_bytes is not None:
            snapshot_bytes = 0
            for idx in indices:
                layer = ctx.model.layers[idx]
                state = opt.state.get(layer, {})
                arrays = (layer.weights, layer.biases, layer.dweights, layer.dbiases, *state.values())
                snapshot_bytes += sum(array.nbytes for array in arrays if array is not None)
            if self.retained_bytes + snapshot_bytes > self.max_bytes:
                return
        layer_data: Dict[int, Dict[str, Any]] = {}
        for idx in indices:
            layer = ctx.model.layers[idx]
            opt_state = opt.state.get(layer)
            copied_state = (
                {k: v.copy() for k, v in opt_state.items()}
                if opt_state is not None
                else {}
            )
            layer_data[idx] = {
                "weights": layer.weights.copy(),
                "biases": layer.biases.copy(),
                "dweights": None if layer.dweights is None else layer.dweights.copy(),
                "dbiases": None if layer.dbiases is None else layer.dbiases.copy(),
                "optimizer_state": copied_state,
            }

        self.snapshots.append(
            {
                "epoch": int(ctx.epoch),
                "step": int(ctx.step),
                "lr": float(opt.current_learning_rate),
                "loss": float(ctx.logs.get("loss", np.nan)),
                "layers": layer_data,
            }
        )
        if self.max_bytes is not None:
            self.retained_bytes += snapshot_bytes

    def to_npz(self, path: str):
        """Save recorded snapshots to a compressed/uncompressed NPZ archive."""
        arrays: Dict[str, Any] = {}
        arrays["steps"] = np.array([s["step"] for s in self.snapshots], dtype=np.int64)
        arrays["epochs"] = np.array([s["epoch"] for s in self.snapshots], dtype=np.int64)
        arrays["lr"] = np.array([s["lr"] for s in self.snapshots], dtype=np.float64)
        arrays["loss"] = np.array([s["loss"] for s in self.snapshots], dtype=np.float64)

        for s_idx, snap in enumerate(self.snapshots):
            for l_idx, data in snap["layers"].items():
                prefix = f"s{s_idx}_l{l_idx}"
                arrays[f"{prefix}_weights"] = data["weights"]
                arrays[f"{prefix}_biases"] = data["biases"]
                if data["dweights"] is not None:
                    arrays[f"{prefix}_dweights"] = data["dweights"]
                if data["dbiases"] is not None:
                    arrays[f"{prefix}_dbiases"] = data["dbiases"]
                for k, v in data["optimizer_state"].items():
                    arrays[f"{prefix}_opt_{k}"] = v

        np.savez(path, **arrays)


class LayerStats(Callback):
    """Track sampled per-layer parameter, gradient, and activation statistics.

    ``track_update_ratio`` copies trainable weights before an update. Disable
    it for lower overhead when that ratio is not needed.
    """

    def __init__(
        self,
        saturation_margin: float = 0.05,
        *,
        every: int = 1,
        track_update_ratio: bool = True,
    ):
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("every must be a positive integer")
        self.saturation_margin = float(saturation_margin)
        self.every = every
        self.track_update_ratio = bool(track_update_ratio)
        self.records: List[Dict[str, Any]] = []
        self._activation_cache: Dict[int, Dict[str, Any]] = {}
        self._weights_before: Dict[int, np.ndarray] = {}

    def on_forward_end(self, ctx: TrainingContext):
        if ctx.step % self.every:
            return
        self._activation_cache = {}
        self._weights_before = {}
        for idx, layer in enumerate(ctx.model.layers):
            if self.track_update_ratio and hasattr(layer, "weights"):
                self._weights_before[idx] = layer.weights.copy()

            out = getattr(layer, "output", None)
            if out is None:
                continue
            stats: Dict[str, Any] = {
                "activation_mean": float(np.mean(out)),
                "activation_std": float(np.std(out)),
                "dead_relu_fraction": None,
                "saturated_fraction": None,
            }
            if isinstance(layer, ReLU):
                stats["dead_relu_fraction"] = float(np.mean(out <= 0))
            elif isinstance(layer, Sigmoid):
                m = self.saturation_margin
                stats["saturated_fraction"] = float(np.mean((out <= m) | (out >= 1.0 - m)))
            elif isinstance(layer, Tanh):
                m = self.saturation_margin
                stats["saturated_fraction"] = float(np.mean(np.abs(out) >= 1.0 - m))
            self._activation_cache[idx] = stats

    def on_update_end(self, ctx: TrainingContext):
        if ctx.step % self.every:
            return
        step_layers: Dict[str, Dict[str, Any]] = {}
        for idx, layer in enumerate(ctx.model.layers):
            entry: Dict[str, Any] = {
                "layer_type": type(layer).__name__,
                "weight_norm": None,
                "gradient_norm": None,
                "update_to_weight_ratio": None,
                "activation_mean": None,
                "activation_std": None,
                "dead_relu_fraction": None,
                "saturated_fraction": None,
            }
            if idx in self._activation_cache:
                entry.update(self._activation_cache[idx])

            if hasattr(layer, "weights"):
                w_norm = float(np.linalg.norm(layer.weights))
                entry["weight_norm"] = w_norm
                if layer.dweights is not None:
                    entry["gradient_norm"] = float(np.linalg.norm(layer.dweights))
                w_before = self._weights_before.get(idx)
                if w_before is not None:
                    update_norm = float(np.linalg.norm(layer.weights - w_before))
                    denom = float(np.linalg.norm(w_before))
                    entry["update_to_weight_ratio"] = (
                        update_norm / denom if denom > 0 else 0.0
                    )
            step_layers[str(idx)] = entry

        self.records.append(
            {
                "epoch": int(ctx.epoch),
                "step": int(ctx.step),
                "layers": step_layers,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"records": list(self.records)}


class HealthCheck(Callback):
    """Detect sampled training anomalies and warn, record, or stop.

    ``action='record'`` is intended for loggers and terminal monitoring: issues
    are attached to the current callback context without writing noisy warnings
    to the terminal.
    """

    def __init__(
        self,
        action: str = "warn",
        exploding_grad_norm: float = 1e3,
        vanishing_grad_norm: float = 1e-8,
        dead_relu_threshold: float = 0.9,
        spike_factor: float = 5.0,
        spike_min_loss: float = 1e-3,
        stall_patience: int = 20,
        stall_min_delta: float = 1e-6,
        every: int = 1,
        *,
        history_limit: int = 512,
    ):
        if action not in ("warn", "record", "stop"):
            raise ValueError("action must be 'warn', 'record', or 'stop'")
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("every must be a positive integer")
        if type(history_limit) is not int or history_limit < 1:
            raise ValueError("history_limit must be a positive integer")
        self.action = action
        self.exploding_grad_norm = float(exploding_grad_norm)
        self.vanishing_grad_norm = float(vanishing_grad_norm)
        self.dead_relu_threshold = float(dead_relu_threshold)
        self.spike_factor = float(spike_factor)
        self.spike_min_loss = float(spike_min_loss)
        self.stall_patience = int(stall_patience)
        self.stall_min_delta = float(stall_min_delta)
        self.every = every
        self.history_limit = history_limit
        self.issues: List[Dict[str, Any]] = []
        self._best_loss: Optional[float] = None
        self._stall_steps: int = 0
        self._prev_loss: Optional[float] = None

    def _report(self, ctx: TrainingContext, kind: str, message: str):
        issue = {
            "epoch": int(ctx.epoch),
            "step": int(ctx.step),
            "kind": kind,
            "message": message,
        }
        self.issues.append(issue)
        if len(self.issues) > self.history_limit:
            del self.issues[0]
        ctx.logs.setdefault("health", []).append(issue)
        if self.action == "warn":
            warnings.warn(f"HealthCheck [{kind}]: {message}", RuntimeWarning, stacklevel=3)
        elif self.action == "stop":
            ctx.stop_training = True

    def on_backward_end(self, ctx: TrainingContext):
        if ctx.step % self.every:
            return
        loss = ctx.logs.get("loss")
        if loss is not None:
            if not np.isfinite(loss):
                self._report(ctx, "nan_or_inf", f"Non-finite loss {loss} at step {ctx.step}")
                return
            if self._prev_loss is not None and self._prev_loss >= self.spike_min_loss:
                if loss > self._prev_loss * self.spike_factor:
                    self._report(
                        ctx,
                        "loss_spike",
                        f"Loss jumped from {self._prev_loss:.4g} to {loss:.4g}",
                    )
            self._prev_loss = float(loss)

            if self._best_loss is None or loss < self._best_loss - self.stall_min_delta:
                self._best_loss = float(loss)
                self._stall_steps = 0
            else:
                self._stall_steps += 1
                if self._stall_steps >= self.stall_patience:
                    self._report(
                        ctx,
                        "loss_stall",
                        f"Loss stalled for {self._stall_steps} steps (best={self._best_loss:.4g})",
                    )
                    self._stall_steps = 0

        for idx, layer in enumerate(ctx.model.layers):
            if hasattr(layer, "weights"):
                if not np.isfinite(layer.weights).all():
                    self._report(ctx, "nan_or_inf", f"Layer {idx} has non-finite weights")
                if layer.dweights is not None:
                    if not np.isfinite(layer.dweights).all():
                        self._report(ctx, "nan_or_inf", f"Layer {idx} has non-finite gradients")
                    else:
                        gnorm = float(np.linalg.norm(layer.dweights))
                        if gnorm > self.exploding_grad_norm:
                            self._report(
                                ctx,
                                "exploding_gradient",
                                f"Layer {idx} grad norm {gnorm:.4g} > {self.exploding_grad_norm}",
                            )
                        elif gnorm < self.vanishing_grad_norm:
                            self._report(
                                ctx,
                                "vanishing_gradient",
                                f"Layer {idx} grad norm {gnorm:.4g} < {self.vanishing_grad_norm}",
                            )
            if isinstance(layer, ReLU) and layer.output is not None:
                dead_frac = float(np.mean(layer.output <= 0))
                if dead_frac >= self.dead_relu_threshold:
                    self._report(
                        ctx,
                        "dead_relu",
                        f"ReLU layer {idx} dead fraction {dead_frac:.3f} >= {self.dead_relu_threshold}",
                    )

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "issues": list(self.issues)}
