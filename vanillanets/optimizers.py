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


class Optimizer_SGD(SGD):
    """Deprecated alias for :class:`SGD` (removed in v1.2.0)."""

    def __init__(self, learning_rate=0.01, decay=0.0, momentum=0.0):
        warnings.warn(
            "Optimizer_SGD is deprecated and will be removed in v1.2.0; "
            "use SGD instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(learning_rate=learning_rate, decay=decay, momentum=momentum)


class Optimizer_Adam(Adam):
    """Deprecated alias for :class:`Adam` (removed in v1.2.0)."""

    def __init__(
        self, learning_rate=0.001, decay=0.0, epsilon=1e-7, beta_1=0.9, beta_2=0.999
    ):
        warnings.warn(
            "Optimizer_Adam is deprecated and will be removed in v1.2.0; "
            "use Adam instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            learning_rate=learning_rate,
            decay=decay,
            epsilon=epsilon,
            beta_1=beta_1,
            beta_2=beta_2,
        )
