import warnings
import weakref

import numpy as np


class _BaseOptimizer:
    """Shared learning-rate decay, step counter, and WeakKeyDictionary state."""

    def __init__(self, learning_rate, decay):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.state = weakref.WeakKeyDictionary()

    def update_learning_rate(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (
                1.0 / (1.0 + self.decay * self.iterations)
            )

    def advance_step(self):
        self.iterations += 1

    def pre_update_lr(self):
        """Deprecated alias for :meth:`update_learning_rate` (removed in v1.3.0)."""
        warnings.warn(
            "pre_update_lr() is deprecated and will be removed in v1.3.0; "
            "use update_learning_rate() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.update_learning_rate()

    def post_update_params(self):
        """Deprecated alias for :meth:`advance_step` (removed in v1.3.0)."""
        warnings.warn(
            "post_update_params() is deprecated and will be removed in v1.3.0; "
            "use advance_step() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.advance_step()

    def reset(self):
        """Clear per-layer optimizer state and reset step tracking."""
        self.state.clear()
        self.iterations = 0
        self.current_learning_rate = self.learning_rate


class SGD(_BaseOptimizer):
    """Stochastic Gradient Descent with optional momentum and learning-rate decay."""

    def __init__(self, learning_rate=0.01, decay=0.0, momentum=0.0):
        super().__init__(learning_rate, decay)
        self.momentum = momentum

    def update_params(self, layer):
        if self.momentum:
            layer_state = self.state.get(layer)
            if layer_state is None:
                layer_state = {
                    "weight_velocity": np.zeros_like(layer.weights),
                    "bias_velocity": np.zeros_like(layer.biases),
                }
                self.state[layer] = layer_state

            weight_updates = (
                self.momentum * layer_state["weight_velocity"]
                - self.current_learning_rate * layer.dweights
            )
            layer_state["weight_velocity"] = weight_updates

            bias_updates = (
                self.momentum * layer_state["bias_velocity"]
                - self.current_learning_rate * layer.dbiases
            )
            layer_state["bias_velocity"] = bias_updates
        else:
            weight_updates = -self.current_learning_rate * layer.dweights
            bias_updates = -self.current_learning_rate * layer.dbiases

        layer.weights += weight_updates
        layer.biases += bias_updates

    def preview_update(self, layer):
        """Return the next parameter deltas without changing model state."""
        if layer.dweights is None or layer.dbiases is None:
            raise ValueError("layer gradients are None; run a backward pass first.")
        lr = self._next_learning_rate()
        if not self.momentum:
            return {
                "weight_delta": -lr * layer.dweights,
                "bias_delta": -lr * layer.dbiases,
            }

        layer_state = self.state.get(layer)
        weight_velocity = (
            layer_state["weight_velocity"] if layer_state is not None else 0.0
        )
        bias_velocity = (
            layer_state["bias_velocity"] if layer_state is not None else 0.0
        )
        return {
            "weight_delta": self.momentum * weight_velocity - lr * layer.dweights,
            "bias_delta": self.momentum * bias_velocity - lr * layer.dbiases,
        }

    def _next_learning_rate(self):
        return (
            self.learning_rate * (1.0 / (1.0 + self.decay * self.iterations))
            if self.decay
            else self.current_learning_rate
        )

    def describe_step(self, layer, index):
        """Return a non-mutating preview of the next weight update at ``index``."""
        if layer.dweights is None:
            raise ValueError("layer.dweights is None; run a backward pass first.")
        row, col = index
        weight = float(layer.weights[row, col])
        gradient = float(layer.dweights[row, col])
        lr = float(self._next_learning_rate())
        if self.momentum:
            layer_state = self.state.get(layer)
            v_prev = float(layer_state["weight_velocity"][row, col]) if layer_state is not None else 0.0
            new_v = self.preview_update(layer)["weight_delta"][row, col]
            delta = new_v
            return {
                "weight": weight,
                "gradient": gradient,
                "lr": lr,
                "v_prev": v_prev,
                "v": new_v,
                "new_v": new_v,
                "delta": delta,
                "new_weight": weight + delta,
                "formula": "v = momentum * v_prev - lr * grad; w_new = w + v",
                "summary": (
                    f"w[{row},{col}]: {weight:.6g} + ({self.momentum} * {v_prev:.6g} "
                    f"- {lr:.6g} * {gradient:.6g}) = {weight + delta:.6g}"
                ),
            }

        delta = -lr * gradient
        return {
            "weight": weight,
            "gradient": gradient,
            "lr": lr,
            "delta": delta,
            "new_weight": weight + delta,
            "formula": "w_new = w - lr * grad",
            "summary": (
                f"w[{row},{col}]: {weight:.6g} - {lr:.6g} * {gradient:.6g} "
                f"= {weight + delta:.6g}"
            ),
        }


class Adam(_BaseOptimizer):
    """Adaptive Moment Estimation optimizer with per-layer moment state."""

    def __init__(
        self, learning_rate=0.001, decay=0.0, epsilon=1e-7, beta_1=0.9, beta_2=0.999
    ):
        super().__init__(learning_rate, decay)
        self.epsilon = epsilon
        self.beta_1 = beta_1
        self.beta_2 = beta_2

    def update_params(self, layer):
        layer_state = self.state.get(layer)
        if layer_state is None:
            layer_state = {
                "weight_first_moment": np.zeros_like(layer.weights),
                "bias_first_moment": np.zeros_like(layer.biases),
                "weight_second_moment": np.zeros_like(layer.weights),
                "bias_second_moment": np.zeros_like(layer.biases),
            }
            self.state[layer] = layer_state

        layer_state["weight_first_moment"] = (
            self.beta_1 * layer_state["weight_first_moment"]
            + (1 - self.beta_1) * layer.dweights
        )
        layer_state["bias_first_moment"] = (
            self.beta_1 * layer_state["bias_first_moment"]
            + (1 - self.beta_1) * layer.dbiases
        )

        # Bias-correct moments using 1-based step count (iterations + 1).
        weight_m_hat = layer_state["weight_first_moment"] / (
            1 - self.beta_1 ** (self.iterations + 1)
        )
        bias_m_hat = layer_state["bias_first_moment"] / (
            1 - self.beta_1 ** (self.iterations + 1)
        )

        layer_state["weight_second_moment"] = (
            self.beta_2 * layer_state["weight_second_moment"]
            + (1 - self.beta_2) * (layer.dweights ** 2)
        )
        layer_state["bias_second_moment"] = (
            self.beta_2 * layer_state["bias_second_moment"]
            + (1 - self.beta_2) * (layer.dbiases ** 2)
        )

        weight_v_hat = layer_state["weight_second_moment"] / (
            1 - self.beta_2 ** (self.iterations + 1)
        )
        bias_v_hat = layer_state["bias_second_moment"] / (
            1 - self.beta_2 ** (self.iterations + 1)
        )

        layer.weights += (
            -self.current_learning_rate
            * weight_m_hat
            / (np.sqrt(weight_v_hat) + self.epsilon)
        )
        layer.biases += (
            -self.current_learning_rate
            * bias_m_hat
            / (np.sqrt(bias_v_hat) + self.epsilon)
        )

    def _next_learning_rate(self):
        return (
            self.learning_rate * (1.0 / (1.0 + self.decay * self.iterations))
            if self.decay
            else self.current_learning_rate
        )

    def preview_update(self, layer):
        """Return the next Adam parameter deltas without changing state."""
        if layer.dweights is None or layer.dbiases is None:
            raise ValueError("layer gradients are None; run a backward pass first.")
        layer_state = self.state.get(layer)
        if layer_state is None:
            weight_m_prev = bias_m_prev = weight_v_prev = bias_v_prev = 0.0
        else:
            weight_m_prev = layer_state["weight_first_moment"]
            bias_m_prev = layer_state["bias_first_moment"]
            weight_v_prev = layer_state["weight_second_moment"]
            bias_v_prev = layer_state["bias_second_moment"]

        t = self.iterations + 1
        weight_m = self.beta_1 * weight_m_prev + (1 - self.beta_1) * layer.dweights
        bias_m = self.beta_1 * bias_m_prev + (1 - self.beta_1) * layer.dbiases
        weight_v = self.beta_2 * weight_v_prev + (1 - self.beta_2) * (layer.dweights ** 2)
        bias_v = self.beta_2 * bias_v_prev + (1 - self.beta_2) * (layer.dbiases ** 2)
        weight_m_hat = weight_m / (1 - self.beta_1 ** t)
        bias_m_hat = bias_m / (1 - self.beta_1 ** t)
        weight_v_hat = weight_v / (1 - self.beta_2 ** t)
        bias_v_hat = bias_v / (1 - self.beta_2 ** t)
        lr = self._next_learning_rate()
        return {
            "weight_delta": -lr * weight_m_hat / (np.sqrt(weight_v_hat) + self.epsilon),
            "bias_delta": -lr * bias_m_hat / (np.sqrt(bias_v_hat) + self.epsilon),
        }

    def describe_step(self, layer, index):
        """Return a non-mutating preview of the next Adam weight update at ``index``."""
        if layer.dweights is None:
            raise ValueError("layer.dweights is None; run a backward pass first.")
        row, col = index
        weight = float(layer.weights[row, col])
        gradient = float(layer.dweights[row, col])
        lr = float(self._next_learning_rate())
        layer_state = self.state.get(layer)
        m_prev = float(layer_state["weight_first_moment"][row, col]) if layer_state is not None else 0.0
        v_prev = float(layer_state["weight_second_moment"][row, col]) if layer_state is not None else 0.0

        t = self.iterations + 1
        m = self.beta_1 * m_prev + (1 - self.beta_1) * gradient
        v = self.beta_2 * v_prev + (1 - self.beta_2) * (gradient ** 2)
        m_hat = m / (1 - self.beta_1 ** t)
        v_hat = v / (1 - self.beta_2 ** t)
        delta = self.preview_update(layer)["weight_delta"][row, col]

        return {
            "weight": weight,
            "gradient": gradient,
            "lr": lr,
            "step": t,
            "m": m,
            "v": v,
            "m_hat": m_hat,
            "v_hat": v_hat,
            "delta": delta,
            "new_weight": weight + delta,
            "formula": (
                "m = b1*m_prev + (1-b1)*g; v = b2*v_prev + (1-b2)*g^2; "
                "m_hat = m/(1-b1^t); v_hat = v/(1-b2^t); "
                "w_new = w - lr * m_hat / (sqrt(v_hat) + eps)"
            ),
            "summary": (
                f"w[{row},{col}] (t={t}): m_hat={m_hat:.6g}, v_hat={v_hat:.6g}, "
                f"delta={delta:.6g} -> {weight + delta:.6g}"
            ),
        }
