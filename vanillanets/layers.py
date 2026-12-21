import warnings

import numpy as np


class DenseLayer:
    def __init__(self, n_inputs, n_neurons, *, init=None, activation=None,
                 distribution='normal', bias_init='zeros', seed=None):
        """
        n_inputs: fan-in
        n_neurons: fan-out
        init: 'he' | 'xavier' | None (defaults to 'xavier' when activation is also None)
        activation: deprecated; removed in v1.3.0. Cannot be combined with init.
                    Maps 'relu' / 'leaky_relu' to 'he', otherwise 'xavier'.
        distribution: 'normal' or 'uniform'
        bias_init: 'zeros' or float (small constant)
        seed: optional int for reproducible weight initialization
        """
        if init is not None and activation is not None:
            raise ValueError(
                "Cannot pass both 'init' and 'activation'; "
                "pass init='he' or init='xavier'."
            )

        if init is None:
            if activation is None:
                init = 'xavier'
            else:
                warnings.warn(
                    "DenseLayer(activation=...) is deprecated and will be removed "
                    "in v1.3.0; pass init='he' or init='xavier' instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                init = 'he' if activation in ('relu', 'leaky_relu') else 'xavier'

        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()

        fan_in, fan_out = n_inputs, n_neurons

        if init == 'he':
            # std = sqrt(2 / fan_in)
            if distribution == 'normal':
                std = np.sqrt(2.0 / fan_in)
                self.weights = rng.normal(0.0, std, size=(fan_in, fan_out))
            else:
                # limit = sqrt(6 / fan_in)
                limit = np.sqrt(6.0 / fan_in)
                self.weights = rng.uniform(-limit, limit, size=(fan_in, fan_out))

        elif init == 'xavier':
            # normal: std = sqrt(2 / (fan_in + fan_out))
            # uniform: limit = sqrt(6 / (fan_in + fan_out))
            denom = (fan_in + fan_out)
            if distribution == 'normal':
                std = np.sqrt(2.0 / denom)
                self.weights = rng.normal(0.0, std, size=(fan_in, fan_out))
            else:
                limit = np.sqrt(6.0 / denom)
                self.weights = rng.uniform(-limit, limit, size=(fan_in, fan_out))

        else:
            raise ValueError("init must be 'he' or 'xavier'")

        # biases: prefer zeros; optionally small positive for ReLU to reduce dead units
        if bias_init == 'zeros':
            self.biases = np.zeros((1, fan_out))
        elif isinstance(bias_init, (int, float)):
            self.biases = np.full((1, fan_out), float(bias_init))
        else:
            raise ValueError("bias_init must be 'zeros' or a numeric constant")

        self.inputs = None
        self.output = None
        self.dweights = None
        self.dbiases = None

    def forward(self, inputs):
        # Remember inputs for backward pass
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, grad_output):
        # Gradients on parameters
        # self.inputs.T is the transposed inputs from the forward pass
        self.dweights = np.dot(self.inputs.T, grad_output)

        # np.sum with axis=0 calculates the sum of gradients for each bias
        # keepdims=True ensures the output shape matches self.biases (1, n_neurons)
        self.dbiases = np.sum(grad_output, axis=0, keepdims=True)

        # Gradient on values to pass to the previous layer
        self.dinputs = np.dot(grad_output, self.weights.T)