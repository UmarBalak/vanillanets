"""
Comprehensive test suite for the nn library.

Covers every class:
- activations.py   : Linear, Sigmoid, ReLU, LeakyReLU, Tanh, Softmax
- losses.py        : BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError
- layers.py        : DenseLayer (init modes, forward, backward)
- optimizers.py    : SGD, Adam
- _fused.py        : _FusedSoftmaxCrossEntropy
- metrics.py       : Accuracy, Precision, Recall, F1Score, ConfusionMatrix,
                      R2Score, MAE, RMSE
- accuracy.py      : Accuracy (legacy)
- model.py         : Model (add/set/finalize/predict/evaluate/fit)

Run with:
    pytest test_vanillanets.py -v
"""

import inspect
import io
import json
import warnings

import numpy as np
import pytest

import vanillanets
from vanillanets._fused import _FusedSoftmaxCrossEntropy
from vanillanets._targets import prepare_targets

from vanillanets.activations import Linear, Sigmoid, ReLU, LeakyReLU, Tanh, Softmax
from vanillanets.losses import (
    BinaryCrossEntropy,
    CategoricalCrossEntropy,
    MeanSquaredError,
)
from vanillanets.callbacks import Callback, History, TrainingContext
from vanillanets.layers import DenseLayer
from vanillanets.monitors import HealthCheck, LayerStats, TrainingRecorder
from vanillanets.optimizers import SGD, Adam
from vanillanets.testing import check_gradients
from vanillanets.views import ConsoleMonitor, LiveMonitor
from vanillanets.metrics import (
    Accuracy as MAccuracy,
    Precision,
    Recall,
    F1Score,
    ConfusionMatrix,
    R2Score,
    MAE,
    RMSE,
)
from vanillanets.model import Model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def numerical_gradient_check(forward_fn, x, dvalues, epsilon=1e-5, tol=1e-3):
    """
    Generic numerical gradient check for an elementwise/forward function.
    forward_fn(x) -> output of same shape as x (used for activations).
    Compares analytic dinputs (computed by caller) against numeric estimate
    of d(output . dvalues_as_weights)/dx via central differences.
    Returns max abs difference.
    """
    grad_numeric = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]

        x[idx] = orig + epsilon
        out_plus = forward_fn(x).copy()

        x[idx] = orig - epsilon
        out_minus = forward_fn(x).copy()

        x[idx] = orig

        # directional derivative weighted by dvalues (sum trick)
        grad_numeric[idx] = np.sum((out_plus - out_minus) * dvalues) / (2 * epsilon)
        it.iternext()

    return grad_numeric


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

class TestActivations:

    def test_linear_forward_backward(self):
        act = Linear()
        x = np.array([[1.0, -2.0, 3.0]])
        act.forward(x)
        assert np.allclose(act.output, x)

        dvalues = np.array([[0.5, 0.5, 0.5]])
        act.backward(dvalues)
        assert np.allclose(act.dinputs, dvalues)

    def test_sigmoid_forward_range(self):
        act = Sigmoid()
        x = np.array([[-100.0, 0.0, 100.0]])
        act.forward(x)
        # output should be bounded in [0, 1] (extreme inputs saturate to 0/1
        # in float64 precision, which is correct)
        assert np.all(act.output >= 0) and np.all(act.output <= 1)
        assert np.isclose(act.output[0, 1], 0.5)

    def test_sigmoid_backward_gradient(self):
        act = Sigmoid()
        x = np.array([[0.5, -0.3, 1.2]])
        act.forward(x)
        dvalues = np.ones_like(x)
        act.backward(dvalues)

        numeric = numerical_gradient_check(
            lambda inp: 1 / (1 + np.exp(-inp)), x.copy(), dvalues
        )
        assert np.allclose(act.dinputs, numeric, atol=1e-3)

    def test_relu_forward(self):
        act = ReLU()
        x = np.array([[-1.0, 0.0, 2.0]])
        act.forward(x)
        assert np.allclose(act.output, [[0.0, 0.0, 2.0]])

    def test_relu_backward(self):
        act = ReLU()
        x = np.array([[-1.0, 0.0, 2.0]])
        act.forward(x)
        dvalues = np.array([[1.0, 1.0, 1.0]])
        act.backward(dvalues)
        # gradient zeroed where input <= 0
        assert np.allclose(act.dinputs, [[0.0, 0.0, 1.0]])

    def test_leaky_relu_forward(self):
        act = LeakyReLU()
        x = np.array([[-10.0, 0.0, 5.0]])
        act.forward(x)
        assert np.allclose(act.output, [[-1.0, 0.0, 5.0]])

    def test_leaky_relu_backward(self):
        act = LeakyReLU()
        x = np.array([[-10.0, 0.0, 5.0]])
        act.forward(x)
        dvalues = np.array([[1.0, 1.0, 1.0]])
        act.backward(dvalues)
        # gradient scaled by 0.1 where input <= 0
        assert np.allclose(act.dinputs, [[0.1, 0.1, 1.0]])

    def test_tanh_forward_range(self):
        act = Tanh()
        x = np.array([[-100.0, 0.0, 100.0]])
        act.forward(x)
        assert np.all(act.output >= -1) and np.all(act.output <= 1)
        assert np.isclose(act.output[0, 1], 0.0)
        # no NaNs from overflow
        assert not np.any(np.isnan(act.output))

    def test_tanh_backward_gradient(self):
        act = Tanh()
        x = np.array([[0.5, -0.3, 1.2]])
        act.forward(x)
        dvalues = np.ones_like(x)
        act.backward(dvalues)

        numeric = numerical_gradient_check(np.tanh, x.copy(), dvalues)
        assert np.allclose(act.dinputs, numeric, atol=1e-3)

    def test_softmax_forward_sums_to_one(self):
        act = Softmax()
        x = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
        act.forward(x)
        sums = np.sum(act.output, axis=1)
        assert np.allclose(sums, 1.0)
        assert np.all(act.output >= 0)

    def test_softmax_numerical_stability(self):
        act = Softmax()
        x = np.array([[1000.0, 1001.0, 1002.0]])
        act.forward(x)
        assert not np.any(np.isnan(act.output))
        assert np.allclose(np.sum(act.output), 1.0)

    def test_softmax_backward_shapes(self):
        act = Softmax()
        x = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.2]])
        act.forward(x)
        dvalues = np.random.randn(*x.shape)
        act.backward(dvalues)
        assert act.dinputs.shape == x.shape


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

class TestLosses:

    def test_binary_cross_entropy_forward(self):
        loss = BinaryCrossEntropy()
        y_pred = np.array([[0.9], [0.1]])
        y_true = np.array([[1.0], [0.0]])
        sample_losses = loss.forward(y_pred, y_true)
        # loss should be small since predictions match labels well
        assert np.all(sample_losses < 0.2)

    def test_binary_cross_entropy_calculate(self):
        loss = BinaryCrossEntropy()
        y_pred = np.array([[0.5], [0.5]])
        y_true = np.array([[1.0], [0.0]])
        mean_loss = loss.calculate(y_pred, y_true)
        # -log(0.5) for each sample
        assert np.isclose(mean_loss, -np.log(0.5), atol=1e-4)

    def test_binary_cross_entropy_clipping(self):
        loss = BinaryCrossEntropy()
        y_pred = np.array([[0.0], [1.0]])  # extreme values
        y_true = np.array([[1.0], [0.0]])
        sample_losses = loss.forward(y_pred, y_true)
        assert not np.any(np.isnan(sample_losses))
        assert not np.any(np.isinf(sample_losses))

    def test_binary_cross_entropy_backward_shape(self):
        loss = BinaryCrossEntropy()
        y_pred = np.array([[0.7], [0.3], [0.5]])
        y_true = np.array([[1.0], [0.0], [1.0]])
        loss.backward(y_pred, y_true)
        assert loss.dinputs.shape == y_pred.shape

    def test_categorical_cross_entropy_sparse_labels(self):
        loss = CategoricalCrossEntropy()
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        y_true = np.array([0, 1])  # sparse labels
        mean_loss = loss.calculate(y_pred, y_true)
        expected = np.mean([-np.log(0.7), -np.log(0.8)])
        assert np.isclose(mean_loss, expected, atol=1e-6)

    def test_categorical_cross_entropy_onehot_labels(self):
        loss = CategoricalCrossEntropy()
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        y_true = np.array([[1, 0, 0], [0, 1, 0]])  # one-hot
        mean_loss = loss.calculate(y_pred, y_true)
        expected = np.mean([-np.log(0.7), -np.log(0.8)])
        assert np.isclose(mean_loss, expected, atol=1e-6)

    def test_categorical_cross_entropy_backward_sparse_vs_onehot(self):
        loss = CategoricalCrossEntropy()
        dvalues = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])

        y_sparse = np.array([0, 1])
        loss.backward(dvalues, y_sparse)
        dinputs_sparse = loss.dinputs.copy()

        y_onehot = np.array([[1, 0, 0], [0, 1, 0]])
        loss.backward(dvalues, y_onehot)
        dinputs_onehot = loss.dinputs.copy()

        assert np.allclose(dinputs_sparse, dinputs_onehot)

    def test_categorical_cross_entropy_backward_clipping(self):
        loss = CategoricalCrossEntropy()
        dvalues = np.array([[0.0, 1.0, 0.0]])  # extreme
        y_true = np.array([0])
        loss.backward(dvalues, y_true)
        assert not np.any(np.isnan(loss.dinputs))
        assert not np.any(np.isinf(loss.dinputs))

    def test_mean_squared_error_forward(self):
        loss = MeanSquaredError()
        y_pred = np.array([[1.0], [2.0]])
        y_true = np.array([[1.5], [2.5]])
        sample_losses = loss.forward(y_pred, y_true)
        assert np.allclose(sample_losses, [0.25, 0.25])

    def test_mean_squared_error_calculate_zero_for_perfect_pred(self):
        loss = MeanSquaredError()
        y_pred = np.array([[3.0], [4.0]])
        y_true = np.array([[3.0], [4.0]])
        mean_loss = loss.calculate(y_pred, y_true)
        assert np.isclose(mean_loss, 0.0)

    def test_mean_squared_error_backward_shape(self):
        loss = MeanSquaredError()
        y_pred = np.array([[1.0, 2.0], [3.0, 4.0]])
        y_true = np.array([[1.5, 2.5], [2.5, 3.5]])
        loss.backward(y_pred, y_true)
        assert loss.dinputs.shape == y_pred.shape


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class TestDenseLayer:

    def test_output_shape(self):
        layer = DenseLayer(4, 6, seed=1)
        x = np.random.randn(10, 4)
        layer.forward(x)
        assert layer.output.shape == (10, 6)

    def test_weight_bias_shapes(self):
        layer = DenseLayer(5, 3, seed=1)
        assert layer.weights.shape == (5, 3)
        assert layer.biases.shape == (1, 3)

    def test_backward_gradient_shapes(self):
        layer = DenseLayer(4, 6, seed=1)
        x = np.random.randn(10, 4)
        layer.forward(x)
        dvalues = np.random.randn(10, 6)
        layer.backward(dvalues)
        assert layer.dweights.shape == layer.weights.shape
        assert layer.dbiases.shape == layer.biases.shape
        assert layer.dinputs.shape == x.shape

    def test_default_init_is_xavier_without_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            layer = DenseLayer(100, 100, seed=1)
        assert not caught
        std = np.std(layer.weights)
        expected = np.sqrt(2.0 / (100 + 100))
        assert 0.5 * expected < std < 2 * expected

    def test_explicit_he_init(self):
        layer = DenseLayer(100, 100, init='he', seed=1)
        std = np.std(layer.weights)
        expected = np.sqrt(2.0 / 100)
        assert 0.5 * expected < std < 2 * expected

    def test_explicit_xavier_init(self):
        layer = DenseLayer(100, 100, init='xavier', seed=1)
        std = np.std(layer.weights)
        expected = np.sqrt(2.0 / (100 + 100))
        assert 0.5 * expected < std < 2 * expected

    def test_removed_activation_keyword_and_auto_rejected(self):
        with pytest.raises(TypeError):
            DenseLayer(10, 10, activation='relu')
        with pytest.raises(ValueError):
            DenseLayer(10, 10, init='auto')

    def test_uniform_distribution_bounds_he(self):
        layer = DenseLayer(100, 50, init='he', distribution='uniform', seed=1)
        limit = np.sqrt(6.0 / 100)
        assert np.all(layer.weights >= -limit - 1e-9)
        assert np.all(layer.weights <= limit + 1e-9)

    def test_uniform_distribution_bounds_xavier(self):
        layer = DenseLayer(100, 50, init='xavier', distribution='uniform', seed=1)
        limit = np.sqrt(6.0 / (100 + 50))
        assert np.all(layer.weights >= -limit - 1e-9)
        assert np.all(layer.weights <= limit + 1e-9)

    def test_invalid_init_raises(self):
        with pytest.raises(ValueError):
            DenseLayer(10, 10, init='bogus')

    def test_bias_init_zeros(self):
        layer = DenseLayer(5, 5, bias_init='zeros', seed=1)
        assert np.allclose(layer.biases, 0.0)

    def test_bias_init_constant(self):
        layer = DenseLayer(5, 5, bias_init=0.01, seed=1)
        assert np.allclose(layer.biases, 0.01)

    def test_invalid_bias_init_raises(self):
        with pytest.raises(ValueError):
            DenseLayer(5, 5, bias_init='bogus')

    def test_seed_reproducibility(self):
        l1 = DenseLayer(10, 10, seed=42)
        l2 = DenseLayer(10, 10, seed=42)
        assert np.allclose(l1.weights, l2.weights)


# ---------------------------------------------------------------------------
# Activation + Loss fusion
# ---------------------------------------------------------------------------

class TestSoftmaxCCEFusion:

    def test_backward_onehot_vs_sparse(self):
        softmax = Softmax()
        inputs = np.array([[1.0, 2.0, 0.5], [0.5, 0.2, 3.0]])
        softmax.forward(inputs)
        dvalues = softmax.output

        combo = _FusedSoftmaxCrossEntropy()
        combo.backward(dvalues, np.array([1, 2]))
        d_sparse = combo.dinputs.copy()

        combo.backward(dvalues, np.array([[0, 1, 0], [0, 0, 1]]))
        d_onehot = combo.dinputs.copy()

        assert np.allclose(d_sparse, d_onehot)

    def test_backward_gradient_correctness(self):
        """
        For softmax+CCE, dinputs = (softmax_output - one_hot_true) / n_samples.
        """
        softmax = Softmax()
        inputs = np.array([[1.0, 2.0, 0.5]])
        softmax.forward(inputs)
        dvalues = softmax.output

        combo = _FusedSoftmaxCrossEntropy()
        combo.backward(dvalues, np.array([1]))

        expected = softmax.output.copy()
        expected[0, 1] -= 1
        expected /= 1
        assert np.allclose(combo.dinputs, expected)

    def test_fused_vs_unfused_gradient_parity(self):
        rng = np.random.default_rng(123)
        X = rng.normal(size=(12, 4))
        y = rng.integers(0, 3, size=12)

        dense_fused = DenseLayer(4, 3, seed=7)
        sm_fused = Softmax()
        dense_fused.forward(X)
        sm_fused.forward(dense_fused.output)
        fused = _FusedSoftmaxCrossEntropy()
        fused.backward(sm_fused.output, y)
        dense_fused.backward(fused.dinputs)

        dense_unfused = DenseLayer(4, 3, seed=7)
        sm_unfused = Softmax()
        cce = CategoricalCrossEntropy()
        dense_unfused.forward(X)
        sm_unfused.forward(dense_unfused.output)
        cce.backward(sm_unfused.output, y)
        sm_unfused.backward(cce.dinputs)
        dense_unfused.backward(sm_unfused.dinputs)

        assert np.allclose(fused.dinputs, sm_unfused.dinputs, atol=1e-12)
        assert np.allclose(dense_fused.dweights, dense_unfused.dweights, atol=1e-12)
        assert np.allclose(dense_fused.dbiases, dense_unfused.dbiases, atol=1e-12)


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------

class TestOptimizers:

    def _make_layer(self):
        layer = DenseLayer(3, 2, seed=1)
        layer.dweights = np.ones_like(layer.weights)
        layer.dbiases = np.ones_like(layer.biases)
        return layer

    def test_sgd_default_lr_is_0_01(self):
        opt = SGD()
        assert opt.learning_rate == 0.01
        assert opt.current_learning_rate == 0.01

    def test_sgd_vanilla_update_direction(self):
        layer = self._make_layer()
        w_before = layer.weights.copy()
        opt = SGD(learning_rate=0.1, momentum=0.0)
        opt.update_params(layer)
        assert np.all(layer.weights < w_before)
        assert np.allclose(layer.weights, w_before - 0.1 * 1.0)

    def test_sgd_with_momentum_stores_velocity_in_optimizer_state(self):
        layer = self._make_layer()
        opt = SGD(learning_rate=0.1, momentum=0.9)
        opt.update_params(layer)
        assert layer in opt.state
        assert "weight_velocity" in opt.state[layer]
        assert "bias_velocity" in opt.state[layer]
        assert not hasattr(layer, "weight_momentums")
        assert not hasattr(layer, "bias_momentums")

    def test_sgd_decay_reduces_lr(self):
        opt = SGD(learning_rate=1.0, decay=0.1)
        opt.update_learning_rate()  # iteration 0 -> no change
        lr0 = opt.current_learning_rate
        opt.iterations = 5
        opt.update_learning_rate()
        lr5 = opt.current_learning_rate
        assert lr5 < lr0

    def test_sgd_advance_step_increments_iterations(self):
        opt = SGD()
        assert opt.iterations == 0
        opt.advance_step()
        assert opt.iterations == 1

    def test_removed_optimizer_hooks_are_not_available(self):
        opt = SGD(learning_rate=1.0, decay=0.1)
        assert not hasattr(opt, "pre_update_lr")
        assert not hasattr(opt, "post_update_params")

    def test_adam_update_stores_moments_in_optimizer_state(self):
        layer = self._make_layer()
        w_before = layer.weights.copy()
        opt = Adam(learning_rate=0.01)
        opt.update_params(layer)
        assert not np.allclose(layer.weights, w_before)
        assert layer in opt.state
        assert set(opt.state[layer].keys()) == {
            "weight_first_moment",
            "bias_first_moment",
            "weight_second_moment",
            "bias_second_moment",
        }
        assert not hasattr(layer, "weight_cache")
        assert not hasattr(layer, "weight_momentums")
        assert not hasattr(layer, "bias_cache")
        assert not hasattr(layer, "bias_momentums")

    def test_adam_decay_reduces_lr(self):
        opt = Adam(learning_rate=1.0, decay=0.1)
        opt.iterations = 5
        opt.update_learning_rate()
        assert opt.current_learning_rate < 1.0

    def test_adam_bias_correction_first_step(self):
        layer = self._make_layer()
        opt = Adam(learning_rate=0.01, beta_1=0.9, beta_2=0.999)
        opt.update_params(layer)
        # after one step, weights should move by approx -lr (bias-corrected ratio ~ 1)
        # for constant gradient of 1, m_hat ~ 1, v_hat ~ 1 -> update ~ -lr
        delta = layer.weights - DenseLayer(3, 2, seed=1).weights
        assert np.allclose(delta, -0.01, atol=1e-3)

    def test_removed_optimizer_aliases_are_not_available(self):
        import vanillanets.optimizers as optimizers

        assert not hasattr(optimizers, "Optimizer_SGD")
        assert not hasattr(optimizers, "Optimizer_Adam")


# ---------------------------------------------------------------------------
# Metrics (metrics.py)
# ---------------------------------------------------------------------------

class TestMetricsBinary:

    def setup_method(self):
        # 6 samples, binary predictions (n,1) and y (n,1)
        self.predictions = np.array([[0.9], [0.2], [0.8], [0.1], [0.7], [0.4]])
        self.y = np.array([[1], [0], [1], [0], [0], [1]])
        # thresholded preds: [1,0,1,0,1,0] vs y [1,0,1,0,0,1]
        # TP=2 (idx0,2), FP=1 (idx4), FN=1(idx5), TN=2(idx1,3)

    def test_accuracy(self):
        acc = MAccuracy().calculate(self.predictions, self.y)
        assert np.isclose(acc, 4 / 6)

    def test_precision(self):
        p = Precision().calculate(self.predictions, self.y)
        assert np.isclose(p, 2 / (2 + 1), atol=1e-6)

    def test_recall(self):
        r = Recall().calculate(self.predictions, self.y)
        assert np.isclose(r, 2 / (2 + 1), atol=1e-6)

    def test_f1_score(self):
        p = Precision().calculate(self.predictions, self.y)
        r = Recall().calculate(self.predictions, self.y)
        f1 = F1Score().calculate(self.predictions, self.y)
        expected = 2 * p * r / (p + r)
        assert np.isclose(f1, expected)

    def test_confusion_matrix_binary(self):
        cm = ConfusionMatrix().calculate(self.predictions, self.y, num_classes=2)
        assert cm.shape == (2, 2)
        assert cm.sum() == 6


class TestMetricsMulticlass:

    def setup_method(self):
        # 3-class softmax-like outputs
        self.predictions = np.array([
            [0.7, 0.2, 0.1],  # pred 0
            [0.1, 0.8, 0.1],  # pred 1
            [0.2, 0.3, 0.5],  # pred 2
            [0.6, 0.3, 0.1],  # pred 0
        ])
        self.y_sparse = np.array([0, 1, 1, 0])  # true labels
        self.y_onehot = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
            [1, 0, 0],
        ])

    def test_accuracy_sparse(self):
        acc = MAccuracy().calculate(self.predictions, self.y_sparse)
        # predicted: [0,1,2,0] vs true [0,1,1,0] -> 3/4 correct
        assert np.isclose(acc, 3 / 4)

    def test_accuracy_onehot_matches_sparse(self):
        acc_sparse = MAccuracy().calculate(self.predictions, self.y_sparse)
        acc_onehot = MAccuracy().calculate(self.predictions, self.y_onehot)
        assert np.isclose(acc_sparse, acc_onehot)

    def test_precision_recall_f1_run_without_error(self):
        p = Precision().calculate(self.predictions, self.y_sparse)
        r = Recall().calculate(self.predictions, self.y_sparse)
        f1 = F1Score().calculate(self.predictions, self.y_sparse)
        assert 0 <= p <= 1
        assert 0 <= r <= 1
        assert 0 <= f1 <= 1

    def test_confusion_matrix_multiclass(self):
        cm = ConfusionMatrix().calculate(self.predictions, self.y_sparse, num_classes=3)
        assert cm.shape == (3, 3)
        assert cm.sum() == 4
        # row 0 (true=0): samples 0 and 3, both predicted 0 -> cm[0,0]==2
        assert cm[0, 0] == 2


class TestMetricsRegression:

    def test_r2_perfect_fit(self):
        y_true = np.array([[1.0], [2.0], [3.0], [4.0]])
        y_pred = y_true.copy()
        r2 = R2Score().calculate(y_pred, y_true)
        assert np.isclose(r2, 1.0, atol=1e-5)

    def test_r2_worse_than_mean(self):
        y_true = np.array([[1.0], [2.0], [3.0], [4.0]])
        y_pred = np.array([[10.0], [-5.0], [20.0], [-3.0]])
        r2 = R2Score().calculate(y_pred, y_true)
        assert r2 < 0

    def test_mae(self):
        y_true = np.array([[1.0], [2.0], [3.0]])
        y_pred = np.array([[1.5], [2.5], [2.0]])
        mae = MAE().calculate(y_pred, y_true)
        assert np.isclose(mae, np.mean([0.5, 0.5, 1.0]))

    def test_rmse(self):
        y_true = np.array([[1.0], [2.0], [3.0]])
        y_pred = np.array([[1.0], [2.0], [5.0]])
        rmse = RMSE().calculate(y_pred, y_true)
        expected = np.sqrt(np.mean([0, 0, 4]))
        assert np.isclose(rmse, expected)

    def test_regression_metrics_accept_1d_y_true(self):
        y_pred = np.array([[1.0], [2.0], [5.0]])
        y_true_1d = np.array([1.0, 2.0, 3.0])
        assert np.isclose(MAE().calculate(y_pred, y_true_1d), 2.0 / 3.0)
        assert np.isclose(RMSE().calculate(y_pred, y_true_1d), np.sqrt(4.0 / 3.0))
        assert np.isfinite(R2Score().calculate(y_pred, y_true_1d))


# ---------------------------------------------------------------------------
# Model integration tests
# ---------------------------------------------------------------------------

class TestModelIntegration:

    def test_binary_classification_pipeline(self):
        np.random.seed(0)
        X = np.random.randn(50, 4)
        y = (X[:, 0] + X[:, 1] > 0).astype(float).reshape(-1, 1)

        model = Model()
        model.add(DenseLayer(4, 8, seed=1))
        model.add(ReLU())
        model.add(DenseLayer(8, 1, seed=2))
        model.add(Sigmoid())

        model.set(
            loss=BinaryCrossEntropy(),
            optimizer=Adam(learning_rate=0.05),
            metrics=[MAccuracy(), Precision(), Recall(), F1Score()],
        )

        loss_before, _ = model.evaluate(X, y)
        model.fit(X, y, epochs=50, print_every=1000)
        loss_after, metrics_after = model.evaluate(X, y)

        assert loss_after < loss_before
        assert 0 <= metrics_after['accuracy'] <= 1

    def test_multiclass_classification_pipeline_uses_fusion(self):
        np.random.seed(0)
        X = np.random.randn(60, 3)
        y = np.random.randint(0, 3, size=60)

        model = Model()
        model.add(DenseLayer(3, 16, seed=1))
        model.add(ReLU())
        model.add(DenseLayer(16, 3, seed=2))
        model.add(Softmax())

        model.set(
            loss=CategoricalCrossEntropy(),
            optimizer=Adam(learning_rate=0.05),
            metrics=[MAccuracy()],
        )

        # confirm the fused softmax+CCE shortcut is active
        assert isinstance(model.softmax_classifier_output, _FusedSoftmaxCrossEntropy)

        loss_before, _ = model.evaluate(X, y)
        model.fit(X, y, epochs=50, print_every=1000)
        loss_after, _ = model.evaluate(X, y)
        assert loss_after < loss_before

    def test_regression_pipeline(self):
        np.random.seed(0)
        X = np.random.randn(100, 2)
        y = (3 * X[:, 0] - 2 * X[:, 1] + 1).reshape(-1, 1)

        model = Model()
        model.add(DenseLayer(2, 16, seed=1))
        model.add(ReLU())
        model.add(DenseLayer(16, 1, seed=2))
        model.add(Linear())

        model.set(
            loss=MeanSquaredError(),
            optimizer=Adam(learning_rate=0.05),
            metrics=[R2Score(), MAE(), RMSE()],
        )

        loss_before, _ = model.evaluate(X, y)
        model.fit(X, y, epochs=100, print_every=1000)
        loss_after, metrics_after = model.evaluate(X, y)

        assert loss_after < loss_before
        assert metrics_after['r2score'] > -1  # sanity, should improve a lot in practice

    def test_predict_matches_evaluate_forward(self):
        np.random.seed(0)
        X = np.random.randn(10, 3)
        y = np.random.randint(0, 2, size=(10, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(3, 5, seed=1))
        model.add(ReLU())
        model.add(DenseLayer(5, 1, seed=2))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=Adam(),
                  metrics=[MAccuracy()])

        preds1 = model.predict(X)
        preds2 = model.predict(X)
        assert np.allclose(preds1, preds2)
        assert preds1.shape == (10, 1)

    def test_validation_data_does_not_break_training(self):
        np.random.seed(0)
        X = np.random.randn(40, 3)
        y = np.random.randint(0, 2, size=(40, 1)).astype(float)
        X_val = np.random.randn(10, 3)
        y_val = np.random.randint(0, 2, size=(10, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(3, 5, seed=1))
        model.add(ReLU())
        model.add(DenseLayer(5, 1, seed=2))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=Adam(),
                  metrics=[MAccuracy()])

        # should not raise
        model.fit(X, y, epochs=5, print_every=1, validation_data=(X_val, y_val))

    def test_removed_accuracy_keyword_is_rejected(self):
        np.random.seed(0)
        X = np.random.randn(20, 2)
        y = np.random.randint(0, 2, size=(20, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(2, 4, seed=1))
        model.add(ReLU())
        model.add(DenseLayer(4, 1, seed=2))
        model.add(Sigmoid())
        with pytest.raises(TypeError, match="accuracy"):
            model.set(loss=BinaryCrossEntropy(), optimizer=Adam(), accuracy=MAccuracy())


# ---------------------------------------------------------------------------
# PR 0.1 regressions: target validation, metric edge cases, vectorization
# ---------------------------------------------------------------------------

class TestPrepareTargetsAndLosses:

    def test_categorical_sparse_1d_and_column_squeezed_when_multiclass(self):
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        _, y_1d = prepare_targets(y_pred, np.array([0, 1]), "categorical")
        _, y_col = prepare_targets(y_pred, np.array([[0], [1]]), "categorical")
        assert y_1d.shape == (2,) and y_col.shape == (2,)
        assert np.array_equal(y_1d, y_col)

        cce = CategoricalCrossEntropy()
        assert np.allclose(cce.forward(y_pred, np.array([0, 1])),
                           cce.forward(y_pred, np.array([[0], [1]])))

    def test_categorical_single_column_keeps_2d_soft_target(self):
        y_pred = np.array([[0.8], [0.6]])
        y_col = np.array([[1.0], [0.5]])
        _, prepared = prepare_targets(y_pred, y_col, "categorical")
        assert prepared.shape == (2, 1)

        cce = CategoricalCrossEntropy()
        losses = cce.forward(y_pred, y_col)
        expected = np.array([-1.0 * np.log(0.8), -0.5 * np.log(0.6)])
        assert np.allclose(losses, expected)

    def test_categorical_soft_targets_forward_and_fused_backward(self):
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
        y_soft = np.array([[0.8, 0.2, 0.0], [0.1, 0.3, 0.6]])

        cce = CategoricalCrossEntropy()
        losses = cce.forward(y_pred, y_soft)
        expected_losses = -np.sum(y_soft * np.log(y_pred), axis=1)
        assert np.allclose(losses, expected_losses)

        # Fused backward must use (dvalues - y_true) / n, not argmax(y_true).
        combo = _FusedSoftmaxCrossEntropy()
        combo.backward(y_pred, y_soft)
        assert np.allclose(combo.dinputs, (y_pred - y_soft) / 2)

        # Soft targets that match one-hot also give exact -sum(y * log(p))
        y_onehot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert np.allclose(cce.forward(y_pred, y_onehot),
                           cce.forward(y_pred, np.array([0, 1])))

    def test_categorical_integral_vs_non_integral_floats(self):
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        _, labels = prepare_targets(y_pred, np.array([0.0, 2.0]), "categorical")
        assert labels.dtype == np.int64
        assert np.array_equal(labels, [0, 2])

        for bad in (np.array([0.5, 1.0]), np.array([[0.0], [1.5]])):
            with pytest.raises(ValueError):
                prepare_targets(y_pred, bad, "categorical")

    def test_binary_and_regression_shape_alignment_and_mismatch(self):
        y_pred_1 = np.array([[0.8], [0.2], [0.4]])
        _, y_exp = prepare_targets(y_pred_1, np.array([1.0, 0.0, 1.0]), "binary")
        assert y_exp.shape == (3, 1)

        # Multi-output (n, 2) keeps (n, 2) and rejects mismatched (n,) or (n, 3)
        y_pred_2 = np.array([[1.0, 2.0], [3.0, 4.0]])
        _, y_2 = prepare_targets(y_pred_2, np.array([[1.0, 2.0], [3.0, 4.0]]), "regression")
        assert y_2.shape == (2, 2)
        with pytest.raises(ValueError):
            prepare_targets(y_pred_2, np.array([1.0, 2.0]), "regression")
        with pytest.raises(ValueError):
            prepare_targets(y_pred_1, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), "binary")

    @pytest.mark.parametrize("bad_array", [
        np.array([[True], [False]]),
        np.array([[1 + 2j], [3 + 0j]]),
        np.array([[None], [1.0]], dtype=object),
        np.array([["0"], ["1"]]),
    ])
    def test_rejects_non_real_numeric_dtypes(self, bad_array):
        good = np.array([[0.5], [0.5]])
        with pytest.raises(ValueError):
            prepare_targets(bad_array, good, "binary")
        with pytest.raises(ValueError):
            prepare_targets(good, bad_array, "binary")

    @pytest.mark.parametrize("bad_val", [np.inf, -np.inf, np.nan])
    def test_rejects_non_finite_values(self, bad_val):
        good = np.array([[0.5, 0.5], [0.5, 0.5]])
        bad_pred = np.array([[bad_val, 0.5], [0.5, 0.5]])
        with pytest.raises(ValueError):
            prepare_targets(bad_pred, np.array([0, 1]), "categorical")
        with pytest.raises(ValueError):
            prepare_targets(good, np.array([[bad_val, 0.0], [0.0, 1.0]]), "categorical")

    @pytest.mark.parametrize("bad_labels", [
        np.array([-1, 0]),
        np.array([0, 3]),
        np.array([0.0, 1e25]),
    ])
    def test_rejects_out_of_range_categorical_labels(self, bad_labels):
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        with pytest.raises(ValueError):
            prepare_targets(y_pred, bad_labels, "categorical")

    def test_rejects_empty_and_mismatched_samples_and_scalar(self):
        with pytest.raises(ValueError):
            prepare_targets(np.empty((0, 2)), np.empty((0,)), "categorical")
        with pytest.raises(ValueError):
            prepare_targets(np.empty((2, 0)), np.array([0, 0]), "categorical")
        with pytest.raises(ValueError):
            prepare_targets(np.array([[0.5], [0.5]]), np.empty((0, 1)), "binary")
        with pytest.raises(ValueError):
            prepare_targets(np.array([[0.5], [0.5]]), np.array([1.0]), "binary")
        with pytest.raises(ValueError):
            prepare_targets(np.array([[0.5, 0.5]]), np.array(0), "categorical")

    def test_rejects_1d_predictions_everywhere(self):
        p_1d = np.array([0.8, 0.2, 0.6])
        y_1d = np.array([1, 0, 1])

        for loss in (BinaryCrossEntropy(), CategoricalCrossEntropy(), MeanSquaredError()):
            with pytest.raises(ValueError):
                loss.forward(p_1d, y_1d)
            with pytest.raises(ValueError):
                loss.backward(p_1d, y_1d)

        with pytest.raises(ValueError):
            _FusedSoftmaxCrossEntropy().backward(p_1d, y_1d)

        for metric in (
            MAccuracy(), Precision(), Recall(), F1Score(),
            ConfusionMatrix(), R2Score(), MAE(), RMSE(),
        ):
            with pytest.raises(ValueError):
                metric.calculate(p_1d, y_1d)


class TestActivationsAndVectorization:

    def test_sigmoid_extreme_inputs_no_runtime_warning(self):
        act = Sigmoid()
        x = np.array([[-1000.0, 0.0, 1000.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            act.forward(x)
        assert np.allclose(act.output, [[0.0, 0.5, 1.0]])

    def test_softmax_backward_vector_vs_loop_parity(self):
        rng = np.random.default_rng(7)
        for shape in ((1, 4), (16, 5), (32, 10)):
            x = rng.normal(size=shape)
            dvalues = rng.normal(size=shape)

            act = Softmax()
            act.forward(x)
            act.backward(dvalues)

            # Reference per-sample explicit Jacobian loop
            expected = np.empty_like(dvalues)
            for idx, (s, g) in enumerate(zip(act.output, dvalues)):
                s_col = s.reshape(-1, 1)
                jac = np.diagflat(s_col) - np.dot(s_col, s_col.T)
                expected[idx] = np.dot(jac, g)

            assert np.allclose(act.dinputs, expected, atol=1e-12)

    def test_categorical_cross_entropy_sparse_vector_vs_loop_parity(self):
        rng = np.random.default_rng(11)
        logits = rng.normal(size=(25, 6))
        sm = Softmax()
        sm.forward(logits)
        y_pred = sm.output
        y_true = rng.integers(0, 6, size=25)

        cce = CategoricalCrossEntropy()
        vec_losses = cce.forward(y_pred, y_true)

        clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
        loop_losses = np.array([-np.log(clipped[i, y_true[i]]) for i in range(len(y_true))])
        assert np.allclose(vec_losses, loop_losses, atol=1e-12)


class TestMetricsEdgeCases:

    def test_5_wide_softmax_batch_with_only_two_classes_uses_multiclass(self):
        # 5-class softmax where only classes 0 and 2 appear in the batch.
        # Predictions: [0, 0, 2, 2], True: [0, 2, 2, 2]
        # Class 0: TP=1, FP=1, FN=0 -> P=0.5, R=1.0
        # Class 2: TP=2, FP=0, FN=1 -> P=1.0, R=2/3
        # Macro Precision = (0.5 + 1.0) / 2 = 0.75, Macro Recall = (1.0 + 2/3) / 2 = 5/6
        preds = np.array([
            [0.9, 0.0, 0.1, 0.0, 0.0],
            [0.8, 0.0, 0.2, 0.0, 0.0],
            [0.1, 0.0, 0.9, 0.0, 0.0],
            [0.1, 0.0, 0.9, 0.0, 0.0],
        ])
        y = np.array([0, 2, 2, 2])
        assert np.isclose(Precision().calculate(preds, y), 0.75)
        assert np.isclose(Recall().calculate(preds, y), 5.0 / 6.0)

    def test_5_wide_softmax_batch_single_class_present(self):
        preds = np.array([
            [0.0, 0.0, 0.0, 0.9, 0.1],
            [0.0, 0.0, 0.0, 0.8, 0.2],
        ])
        y = np.array([3, 3])
        assert np.isclose(Precision().calculate(preds, y), 1.0)
        assert np.isclose(Recall().calculate(preds, y), 1.0)
        assert np.isclose(F1Score().calculate(preds, y), 1.0)

    def test_zero_denominator_scores_zero_without_stabilizer(self):
        # Binary: no positive predictions -> Precision == 0.0; no positive labels -> Recall == 0.0
        preds_all_neg = np.array([[0.1], [0.2]])
        y_some_pos = np.array([[1], [0]])
        assert Precision().calculate(preds_all_neg, y_some_pos) == 0.0

        preds_all_pos = np.array([[0.9], [0.8]])
        y_all_neg = np.array([[0], [0]])
        assert Recall().calculate(preds_all_pos, y_all_neg) == 0.0

    def test_f1_all_wrong_is_exact_zero(self):
        # Binary all wrong
        preds_bin = np.array([[0.9], [0.1], [0.8]])
        y_bin = np.array([[0], [1], [0]])
        assert Precision().calculate(preds_bin, y_bin) == 0.0
        assert Recall().calculate(preds_bin, y_bin) == 0.0
        assert F1Score().calculate(preds_bin, y_bin) == 0.0

        # Multiclass all wrong
        preds_multi = np.array([
            [0.8, 0.1, 0.1],  # pred 0
            [0.1, 0.8, 0.1],  # pred 1
            [0.1, 0.1, 0.8],  # pred 2
        ])
        y_multi = np.array([1, 2, 0])
        assert Precision().calculate(preds_multi, y_multi) == 0.0
        assert Recall().calculate(preds_multi, y_multi) == 0.0
        assert F1Score().calculate(preds_multi, y_multi) == 0.0


# ---------------------------------------------------------------------------
# PR 0.2 regressions: optimizer state, _fused, Model lifecycle & metrics
# ---------------------------------------------------------------------------

class TestPR02LifecycleAndState:

    def test_init_defaults_and_fused_not_exported(self):
        model = Model()
        assert model.loss is None
        assert model.optimizer is None

        layer = DenseLayer(3, 2, seed=1)
        assert layer.inputs is None
        assert layer.dweights is None
        assert layer.dbiases is None

        assert not hasattr(vanillanets, "_FusedSoftmaxCrossEntropy")
        assert "_FusedSoftmaxCrossEntropy" not in vanillanets.__all__
        assert not hasattr(_FusedSoftmaxCrossEntropy, "forward")

    def test_empty_model_and_pre_set_finalize_are_safe(self):
        empty = Model()
        empty.finalize()
        assert empty.softmax_classifier_output is None

        no_loss = Model()
        no_loss.add(DenseLayer(3, 3, seed=1))
        no_loss.add(Softmax())
        no_loss.finalize()
        assert no_loss.softmax_classifier_output is None

    def test_switch_cce_to_mse_clears_stale_fused_head(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 3))
        y_cat = rng.integers(0, 3, size=10)
        y_reg = rng.normal(size=(10, 3))

        model = Model()
        model.add(DenseLayer(3, 3, seed=1))
        model.add(Softmax())
        model.set(loss=CategoricalCrossEntropy(), optimizer=Adam())
        assert isinstance(model.softmax_classifier_output, _FusedSoftmaxCrossEntropy)

        model.set(loss=MeanSquaredError(), optimizer=Adam())
        assert model.softmax_classifier_output is None
        model.fit(X, y_reg, epochs=2, print_every=10)
        # Switch back to CCE -> fused head restored
        model.set(loss=CategoricalCrossEntropy(), optimizer=Adam())
        assert isinstance(model.softmax_classifier_output, _FusedSoftmaxCrossEntropy)
        model.fit(X, y_cat, epochs=2, print_every=10)

    def test_swap_adam_to_sgd_and_new_adam_on_same_layers(self):
        layer = DenseLayer(3, 2, seed=1)
        layer.dweights = np.ones_like(layer.weights)
        layer.dbiases = np.ones_like(layer.biases)

        adam1 = Adam(learning_rate=0.01)
        adam1.update_params(layer)
        adam1.advance_step()
        assert layer in adam1.state

        # Swapping to SGD with momentum uses its own WeakKeyDictionary state.
        sgd = SGD(learning_rate=0.01, momentum=0.9)
        assert len(sgd.state) == 0
        sgd.update_params(layer)
        assert set(sgd.state[layer].keys()) == {"weight_velocity", "bias_velocity"}
        assert not hasattr(layer, "weight_momentums")
        assert not hasattr(layer, "weight_cache")

        # A fresh Adam on already-trained layers starts with zero moments.
        adam2 = Adam(learning_rate=0.01)
        assert len(adam2.state) == 0
        w_before = layer.weights.copy()
        adam2.update_params(layer)
        # First step with dweights=1 starts moments at zero, so update ~ -lr.
        assert np.allclose(layer.weights - w_before, -0.01, atol=1e-3)
        assert np.allclose(adam2.state[layer]["weight_first_moment"], 0.1)

    def test_reset_optimizer_flag_on_model_set(self):
        X = np.ones((4, 2))
        y = np.array([[1.0], [0.0], [1.0], [0.0]])

        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        opt = Adam(learning_rate=0.01, decay=0.1)
        model.set(loss=BinaryCrossEntropy(), optimizer=opt)
        model.fit(X, y, epochs=3, print_every=10)
        assert opt.iterations == 3
        assert len(opt.state) == 1

        # Default reset_optimizer=False keeps optimizer state and iterations.
        model.set(loss=BinaryCrossEntropy(), optimizer=opt)
        assert opt.iterations == 3
        assert len(opt.state) == 1

        # reset_optimizer=True clears state and resets iterations/lr.
        model.set(loss=BinaryCrossEntropy(), optimizer=opt, reset_optimizer=True)
        assert opt.iterations == 0
        assert opt.current_learning_rate == opt.learning_rate
        assert len(opt.state) == 0

    def test_returns_scalar_flags_and_rejection(self):
        assert ConfusionMatrix.returns_scalar is False
        for cls in (MAccuracy, Precision, Recall, F1Score, R2Score, MAE, RMSE):
            assert cls.returns_scalar is True

        model = Model()
        model.add(DenseLayer(2, 2, seed=1))
        model.add(Softmax())

        with pytest.raises(ValueError, match=r"evaluate\(\)|\.calculate\(\)"):
            model.set(
                loss=CategoricalCrossEntropy(),
                optimizer=Adam(),
                metrics=[ConfusionMatrix()],
            )

        # Rejection uses returns_scalar, not isinstance(ConfusionMatrix).
        class CustomMatrixMetric:
            returns_scalar = False

            def calculate(self, predictions, y):
                return np.zeros((2, 2))

        with pytest.raises(ValueError, match="returns_scalar=False"):
            model.set(
                loss=CategoricalCrossEntropy(),
                optimizer=Adam(),
                metrics={"custom": CustomMatrixMetric()},
            )

    def test_metric_list_collisions_are_rejected_without_mutation(self):
        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        initial_loss = BinaryCrossEntropy()
        initial_opt = Adam()
        model.set(loss=initial_loss, optimizer=initial_opt, metrics=[Precision()])

        # Duplicate derived names in list are rejected without mutating model.
        with pytest.raises(ValueError):
            model.set(
                loss=MeanSquaredError(),
                optimizer=SGD(),
                metrics=[MAccuracy(), MAccuracy()],
            )
        assert model.loss is initial_loss

        with pytest.raises(TypeError, match="accuracy"):
            model.set(loss=BinaryCrossEntropy(), optimizer=Adam(), accuracy=MAccuracy())


# ---------------------------------------------------------------------------
# PR 0.3 regressions: PEP 562, deprecations, version fallback, metadata
# ---------------------------------------------------------------------------

class TestPR03DeprecationsAndMetadata:

    def test_import_vanillanets_is_silent_without_removed_legacy_accuracy(self):
        import subprocess
        import sys

        code = (
            "import sys, warnings\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            "    import vanillanets\n"
            "    assert not caught, f'Unexpected warnings: {caught}'\n"
            "    assert 'Accuracy_Legacy' not in vanillanets.__all__\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0

    def test_removed_legacy_accuracy_and_unknown_attr_raise(self):
        with pytest.raises(AttributeError):
            _ = vanillanets.Accuracy_Legacy
        with pytest.raises(AttributeError):
            _ = vanillanets.NoSuchPublicSymbol

    def test_removed_phase_zero_aliases_are_not_exported(self):
        assert "Optimizer_SGD" not in vanillanets.__all__
        assert "Optimizer_Adam" not in vanillanets.__all__
        assert "SparseCategoricalCrossEntropy" not in vanillanets.__all__

    def test_version_fallback_when_distribution_not_found(self, monkeypatch):
        import importlib
        import importlib.metadata

        def raise_not_found(_name):
            raise importlib.metadata.PackageNotFoundError(_name)

        monkeypatch.setattr(importlib.metadata, "version", raise_not_found)
        importlib.reload(vanillanets)
        try:
            assert vanillanets.__version__ == "0.0.0+dev"
        finally:
            monkeypatch.undo()
            importlib.reload(vanillanets)

    def test_pyproject_single_source_metadata(self):
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        assert not (root / "setup.py").exists()
        assert not (root / "requirements.txt").exists()

        pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8")
        assert 'version = "1.4.0"' in pyproject_text
        assert 'requires-python = ">=3.9"' in pyproject_text
        assert '"numpy>=1.23"' in pyproject_text
        assert '"Development Status :: 4 - Beta"' in pyproject_text
        assert '"Programming Language :: Python :: 3.13"' in pyproject_text
        assert '"Programming Language :: Python :: 3.8"' not in pyproject_text
        assert 'Documentation = "https://vanillanets.cohernt.xyz"' in pyproject_text
        assert "examples = [" not in pyproject_text
        assert "plots = [" not in pyproject_text
        assert 'monitor = [' in pyproject_text and '"rich>=13"' in pyproject_text
        assert "py.typed" not in pyproject_text


# ---------------------------------------------------------------------------
# Phase 1: mini-batch fit, train_step, callbacks, History, grad_output
# ---------------------------------------------------------------------------

class TestPhase1TrainingLoop:

    def test_grad_output_parameter_name_everywhere(self):
        for cls in (DenseLayer, Linear, Sigmoid, ReLU, LeakyReLU, Tanh, Softmax):
            params = list(inspect.signature(cls.backward).parameters.keys())
            assert params[1] == "grad_output", f"{cls.__name__}.backward uses {params}"
        for cls in (
            BinaryCrossEntropy,
            CategoricalCrossEntropy,
            MeanSquaredError,
            _FusedSoftmaxCrossEntropy,
        ):
            params = list(inspect.signature(cls.backward).parameters.keys())
            assert params[1] == "grad_output", f"{cls.__name__}.backward uses {params}"

    def test_batch_size_n_matches_full_batch(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(15, 4))
        y = rng.integers(0, 3, size=15)

        def make_model():
            m = Model()
            m.add(DenseLayer(4, 6, init="he", seed=1))
            m.add(ReLU())
            m.add(DenseLayer(6, 3, init="xavier", seed=2))
            m.add(Softmax())
            m.set(
                loss=CategoricalCrossEntropy(),
                optimizer=Adam(learning_rate=0.02, decay=1e-3),
                metrics={"accuracy": MAccuracy()},
            )
            return m

        m_full = make_model()
        h_full = m_full.fit(X, y, epochs=5, batch_size=None, shuffle=False, print_every=0)

        m_batch = make_model()
        h_batch = m_batch.fit(X, y, epochs=5, batch_size=len(X), shuffle=False, print_every=0)

        assert np.allclose(m_full.layers[0].weights, m_batch.layers[0].weights)
        assert np.allclose(m_full.layers[2].weights, m_batch.layers[2].weights)
        assert np.allclose(h_full.loss, h_batch.loss)
        assert np.allclose(h_full.metrics["accuracy"], h_batch.metrics["accuracy"])

    def test_repeated_fit_advances_global_counters_and_train_step(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 2))
        y = rng.integers(0, 2, size=(10, 1)).astype(float)

        model = Model(seed=42)
        model.add(DenseLayer(2, 1, init="xavier", seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD(learning_rate=0.01), metrics=[MAccuracy()])

        h1 = model.fit(X, y, epochs=2, batch_size=5, print_every=0)
        assert model.epoch == 2 and model.step == 4
        assert h1.epochs == [1, 2]
        assert h1.steps == [1, 2, 3, 4]

        h2 = model.fit(X, y, epochs=3, batch_size=5, print_every=0)
        assert model.epoch == 5 and model.step == 10
        assert h2.epochs == [3, 4, 5]
        assert h2.steps == [5, 6, 7, 8, 9, 10]

        step_info = model.train_step(X[:4], y[:4])
        assert model.step == 11
        assert set(step_info.keys()) == {"loss", "metrics", "lr"}

    def test_seed_affects_shuffle_only_not_layer_weights(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(12, 3))
        y = rng.integers(0, 2, size=(12, 1)).astype(float)

        def build():
            m = Model(seed=99)
            m.add(DenseLayer(3, 4, init="he", seed=7))
            m.add(ReLU())
            m.add(DenseLayer(4, 1, init="xavier", seed=8))
            m.add(Sigmoid())
            m.set(loss=BinaryCrossEntropy(), optimizer=SGD(learning_rate=0.05))
            return m

        m1 = build()
        w_init = m1.layers[0].weights.copy()
        h1 = m1.fit(X, y, epochs=2, batch_size=4, shuffle=True, seed=123, print_every=0)

        m2 = build()
        assert np.array_equal(m2.layers[0].weights, w_init)
        h2 = m2.fit(X, y, epochs=2, batch_size=4, shuffle=True, seed=123, print_every=0)

        assert np.allclose(h1.step_loss, h2.step_loss)
        assert np.allclose(m1.layers[0].weights, m2.layers[0].weights)

    def test_epoch_metrics_are_sample_weighted_across_partial_last_batch(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(5, 2))
        y = np.array([[1.0], [0.0], [1.0], [0.0], [1.0]])

        model = Model()
        model.add(DenseLayer(2, 1, init="xavier", seed=1))
        model.add(Sigmoid())
        model.set(
            loss=BinaryCrossEntropy(),
            optimizer=SGD(learning_rate=0.0),  # keep weights fixed to check exact weighting
            metrics={"accuracy": MAccuracy()},
        )

        # batch_size=4 over 5 rows -> sizes [4, 1]
        history = model.fit(X, y, epochs=1, batch_size=4, shuffle=False, print_every=0)
        assert len(history.step_loss) == 2

        expected_loss = (4 * history.step_loss[0] + 1 * history.step_loss[1]) / 5.0
        unweighted_loss = (history.step_loss[0] + history.step_loss[1]) / 2.0
        assert np.isclose(history.loss[0], expected_loss, atol=1e-12)
        if not np.isclose(history.step_loss[0], history.step_loss[1]):
            assert not np.isclose(history.loss[0], unweighted_loss)

        expected_acc = (
            4 * history.step_metrics["accuracy"][0]
            + 1 * history.step_metrics["accuracy"][1]
        ) / 5.0
        assert np.isclose(history.metrics["accuracy"][0], expected_acc, atol=1e-12)

    def test_callback_hook_order_and_counts_multiepoch_minibatch(self):
        events = []

        class Recorder(Callback):
            def on_train_begin(self, ctx):
                events.append(("train_begin", ctx.epoch, ctx.step))

            def on_train_end(self, ctx):
                events.append(("train_end", ctx.epoch, ctx.step))

            def on_epoch_begin(self, ctx):
                events.append(("epoch_begin", ctx.epoch, ctx.step))

            def on_epoch_end(self, ctx):
                events.append(("epoch_end", ctx.epoch, ctx.step))

            def on_forward_end(self, ctx):
                events.append(("forward_end", ctx.epoch, ctx.step))

            def on_loss_end(self, ctx):
                events.append(("loss_end", ctx.epoch, ctx.step))

            def on_backward_end(self, ctx):
                events.append(("backward_end", ctx.epoch, ctx.step))

            def on_update_end(self, ctx):
                events.append(("update_end", ctx.epoch, ctx.step))

        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 2))
        y = rng.integers(0, 2, size=(10, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD(learning_rate=0.01), metrics=[MAccuracy()])

        history = model.fit(X, y, epochs=2, batch_size=4, print_every=0, callbacks=[Recorder()])
        assert isinstance(history, History)

        names = [e[0] for e in events]
        expected_epoch = (
            ["epoch_begin"]
            + ["forward_end", "loss_end", "backward_end", "update_end"] * 3
            + ["epoch_end"]
        )
        assert names == ["train_begin"] + expected_epoch * 2 + ["train_end"]

    def test_callback_context_reports_total_steps(self):
        total_steps = []

        class Recorder(Callback):
            def on_train_begin(self, ctx):
                total_steps.append(ctx.total_steps)

        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 2))
        y = rng.integers(0, 2, size=(10, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD(), metrics=[MAccuracy()])

        model.fit(X, y, epochs=2, batch_size=4, print_every=0, callbacks=[Recorder()])

        assert total_steps == [6]

    def test_callback_context_has_run_id_and_stage_metadata(self):
        stages = []
        run_ids = []

        class Recorder(Callback):
            def on_train_begin(self, ctx):
                run_ids.append(ctx.run_id)
                stages.append(ctx.stage)

            def on_forward_end(self, ctx):
                stages.append(ctx.stage)

            def on_loss_end(self, ctx):
                stages.append(ctx.stage)

            def on_backward_end(self, ctx):
                stages.append(ctx.stage)

            def on_update_end(self, ctx):
                stages.append(ctx.stage)

            def on_epoch_end(self, ctx):
                stages.append(ctx.stage)

            def on_train_end(self, ctx):
                stages.append(ctx.stage)

        rng = np.random.default_rng(0)
        X = rng.normal(size=(4, 2))
        y = rng.integers(0, 2, size=(4, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD())

        model.fit(X, y, epochs=1, batch_size=4, print_every=0, callbacks=[Recorder()])

        assert run_ids and run_ids[0]
        assert stages == [
            "train_begin",
            "forward_end",
            "loss_end",
            "backward_end",
            "update_end",
            "epoch_end",
            "train_end",
        ]

    def test_validation_frequency_and_needs_validation(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 2))
        y = rng.integers(0, 2, size=(8, 1)).astype(float)

        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD(), metrics=[MAccuracy()])

        # Without needs_validation, validation runs only on print epochs.
        h_print_only = model.fit(
            X, y, epochs=4, print_every=2, validation_data=(X, y)
        )
        assert [v is not None for v in h_print_only.val_loss] == [False, True, False, True]

        # With needs_validation=True, validation runs every epoch.
        class ValWatcher(Callback):
            needs_validation = True

        h_every = model.fit(
            X, y, epochs=4, print_every=2, validation_data=(X, y), callbacks=[ValWatcher()]
        )
        assert all(v is not None for v in h_every.val_loss)

    def test_stop_training_and_history_json_roundtrip(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 2))
        y = rng.integers(0, 2, size=(8, 1)).astype(float)

        ended = []

        class StopAtEpoch2(Callback):
            def on_epoch_end(self, ctx):
                if ctx.epoch == 2:
                    ctx.stop_training = True

            def on_train_end(self, ctx):
                ended.append(ctx.epoch)

        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=Adam(), metrics=[MAccuracy()])

        history = model.fit(
            X, y, epochs=5, batch_size=4, print_every=0,
            validation_data=(X, y), callbacks=[StopAtEpoch2()],
        )
        assert history.epochs == [1, 2]
        assert ended == [2]

        payload = json.dumps(history.to_dict(), default=list)
        parsed = json.loads(payload)
        assert parsed["epochs"] == [1, 2]
        assert len(parsed["step_loss"]) == 4
        assert parsed["elapsed_seconds"] >= 0
        assert parsed["config"]["batch_size"] == 4


# ---------------------------------------------------------------------------
# Phase 2: inspection, persistence, recorder, and gradient checking
# ---------------------------------------------------------------------------

class TestPhase2Inspection:

    @staticmethod
    def _categorical_model():
        model = Model()
        model.add(DenseLayer(2, 3, init="he", seed=1))
        model.add(ReLU())
        model.add(DenseLayer(3, 2, init="xavier", seed=2))
        model.add(Softmax())
        model.set(
            loss=CategoricalCrossEntropy(),
            optimizer=Adam(learning_rate=0.01),
            metrics={"accuracy": MAccuracy()},
        )
        return model

    def test_trace_returns_probe_data_and_restores_training_caches(self):
        X = np.array([[0.2, -0.5], [0.4, 0.1], [-0.1, 0.3]])
        y = np.array([0, 1, 0])
        model = self._categorical_model()
        model.train_step(X, y)
        cached = [
            {attr: getattr(layer, attr, None) for attr in ("inputs", "output", "dinputs", "dweights", "dbiases")}
            for layer in model.layers
        ]
        weights_before = [layer.weights.copy() for layer in model.layers if hasattr(layer, "weights")]
        state_before = {
            layer: {name: array.copy() for name, array in state.items()}
            for layer, state in model.optimizer.state.items()
        }

        result = model.trace(X[:2], y[:2])

        assert result["per_sample_loss"].shape == (2,)
        assert result["layers"][-1]["fused"] is True
        assert result["layers"][-1]["dweights"] is None
        assert len(result["optimizer_update"]) == 2
        for layer, saved in zip(model.layers, cached):
            for attr, value in saved.items():
                restored = getattr(layer, attr, None)
                if value is None:
                    assert restored is None
                else:
                    assert np.array_equal(restored, value)
        for layer, before in zip((l for l in model.layers if hasattr(l, "weights")), weights_before):
            assert np.array_equal(layer.weights, before)
        for layer, state in state_before.items():
            for name, before in state.items():
                assert np.array_equal(model.optimizer.state[layer][name], before)

    def test_trace_preview_matches_next_update(self):
        X = np.array([[0.2, -0.5], [0.4, 0.1], [-0.1, 0.3]])
        y = np.array([0, 1, 0])
        model = self._categorical_model()
        traced = model.trace(X, y)
        expected = {entry["index"]: entry for entry in traced["optimizer_update"]}
        before = {
            index: layer.weights.copy()
            for index, layer in enumerate(model.layers)
            if hasattr(layer, "weights")
        }
        model.train_step(X, y)
        for index, weights in before.items():
            assert np.allclose(
                model.layers[index].weights - weights,
                expected[index]["weight_delta"],
            )

    def test_per_sample_loss_reduces_binary_outputs_only_at_public_boundary(self):
        model = Model()
        model.add(DenseLayer(2, 2, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD())
        X = np.array([[0.1, 0.4], [0.2, -0.5]])
        y = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert model.loss.forward(model.predict(X), y).shape == (2, 2)
        assert model.per_sample_loss(X, y).shape == (2,)

    def test_describe_step_is_the_next_real_delta(self):
        layer = DenseLayer(2, 2, seed=1)
        layer.dweights = np.full_like(layer.weights, 0.25)
        layer.dbiases = np.full_like(layer.biases, -0.5)
        for optimizer in (SGD(learning_rate=0.1, momentum=0.9), Adam(learning_rate=0.1)):
            preview = optimizer.describe_step(layer, (0, 1))
            before = layer.weights.copy()
            optimizer.update_params(layer)
            assert np.isclose(layer.weights[0, 1] - before[0, 1], preview["delta"])

    def test_snapshot_save_and_load_preserve_predictions_but_reset_optimizer_state(self, tmp_path):
        X = np.array([[0.2, -0.5], [0.4, 0.1], [-0.1, 0.3]])
        y = np.array([0, 1, 0])
        model = self._categorical_model()
        model.train_step(X, y)
        snapshot = model.snapshot()
        snapshot[0]["weights"][:] = 0
        assert not np.all(model.layers[0].weights == 0)

        path = tmp_path / "classification_model"
        expected = model.predict(X).copy()
        model.save(path)
        loaded = Model.load(path)
        assert np.allclose(loaded.predict(X), expected)
        assert len(loaded.optimizer.state) == 0
        assert "Total parameters" in loaded.summary()

    def test_recorder_stats_healthcheck_and_gradient_checker(self, tmp_path):
        X = np.array([[0.2, -0.5], [0.4, 0.1], [-0.1, 0.3]])
        y = np.array([0, 1, 0])
        model = self._categorical_model()
        recorder = TrainingRecorder(every=1, max_snapshots=1)
        stats = LayerStats()
        health = HealthCheck(action="stop", dead_relu_threshold=1.1)
        model.fit(X, y, epochs=1, batch_size=2, print_every=0, callbacks=[recorder, stats, health])
        assert len(recorder.snapshots) == 1
        assert stats.records and "activation_mean" in stats.records[0]["layers"]["1"]
        recorder.to_npz(tmp_path / "recording.npz")
        assert (tmp_path / "recording.npz").exists()
        report = check_gradients(self._categorical_model(), X[:2], y[:2])
        assert report["passed"], report

    def test_gradient_checker_covers_cce_mse_and_bce_networks(self):
        X = np.array([[0.2, -0.5], [0.4, 0.1]])

        cce = self._categorical_model()
        cce_report = check_gradients(cce, X, np.array([0, 1]))

        mse = Model()
        mse.add(DenseLayer(2, 2, seed=3))
        mse.add(Tanh())
        mse.set(loss=MeanSquaredError(), optimizer=SGD())
        mse_report = check_gradients(mse, X, np.array([[0.1, -0.2], [0.3, 0.4]]))

        bce = Model()
        bce.add(DenseLayer(2, 1, seed=4))
        bce.add(Sigmoid())
        bce.set(loss=BinaryCrossEntropy(), optimizer=SGD())
        bce_report = check_gradients(bce, X, np.array([[1.0], [0.0]]))

        for report in (cce_report, mse_report, bce_report):
            assert report["passed"], report
            assert report["max_relative_error"] < 1e-5


# ---------------------------------------------------------------------------
# Phase 3: local views and final deprecation removal
# ---------------------------------------------------------------------------

class TestPhase3Views:

    @staticmethod
    def _model():
        model = Model()
        model.add(DenseLayer(2, 1, seed=1))
        model.add(Sigmoid())
        model.set(loss=BinaryCrossEntropy(), optimizer=SGD(), metrics={"accuracy": MAccuracy()})
        return model

    def test_console_monitor_writes_epoch_logs_without_ansi_when_disabled(self):
        monitor_output = io.StringIO()
        model = self._model()
        monitor = ConsoleMonitor(every=2, stream=monitor_output, color=False)
        ctx = TrainingContext(
            model=model,
            epoch=1,
            logs={"loss": 0.8, "accuracy": 0.5, "lr": 0.01},
        )
        monitor.on_epoch_end(ctx)
        assert monitor_output.getvalue() == ""
        ctx.epoch = 2
        monitor.on_epoch_end(ctx)
        text = monitor_output.getvalue()
        assert "epoch 2" in text and "loss=0.80000" in text
        assert "\033" not in text

    def test_live_monitor_tracks_scalar_batch_events_with_batch_progress(self):
        output = io.StringIO()
        monitor = LiveMonitor(
            every=1,
            refresh_per_second=100,
            history_size=2,
            stream=output,
            source="none",
            env=False,
            auto_init=False,
        )
        model = self._model()
        X = np.array([[0.1, 0.2], [0.2, 0.3], [-0.1, 0.4], [0.4, -0.2]])
        y = np.array([[1.0], [0.0], [1.0], [0.0]])

        model.fit(X, y, epochs=1, batch_size=2, print_every=0, callbacks=[monitor])

        assert len(monitor.events) == 2
        assert monitor.events[-1]["batch"] == 2
        assert monitor.events[-1]["batches"] == 2
        assert "loss" in monitor.events[-1]["logs"]
        assert len(monitor.losses) == 2

    def test_live_monitor_rich_render_has_progress_and_loss_trend(self):
        pytest.importorskip("rich")
        from rich.console import Console

        model = self._model()
        ctx = TrainingContext(
            model=model,
            epoch=3,
            step=277,
            total_epochs=40,
            logs={"loss": 0.42, "lr": 0.001, "r2": 0.86},
        )
        monitor = LiveMonitor(
            refresh_per_second=20,
            source="none",
            env=False,
            auto_init=False,
        )
        monitor.on_train_begin(ctx)
        monitor._trend.append(0.7)
        monitor._trend.append(0.55)
        monitor._trend.append(0.42)
        try:
            event = {
                "epoch": 3,
                "batch": 5,
                "batches": 94,
                "step": 277,
                "logs": ctx.logs,
            }
            output = io.StringIO()
            Console(file=output, force_terminal=True, width=100).print(
                monitor._render_rich(event, ctx)
            )
            rendered = output.getvalue()
            assert "Epoch" in rendered
            assert "Batch" in rendered
            assert "Loss trend" in rendered
            assert "R2" in rendered and "0.8600" in rendered
        finally:
            monitor.on_train_end(ctx)

    def test_layer_stats_can_be_sampled(self):
        stats = LayerStats(every=2, track_update_ratio=False)
        model = self._model()
        X = np.array([[0.1, 0.2], [0.2, 0.3], [-0.1, 0.4], [0.4, -0.2]])
        y = np.array([[1.0], [0.0], [1.0], [0.0]])
        model.fit(
            X,
            y,
            epochs=1,
            batch_size=2,
            print_every=0,
            callbacks=[stats],
        )
        assert len(stats.records) == 1
        assert stats._weights_before == {}

    def test_health_record_mode_records_issue_without_terminal_warning(self):
        model = self._model()
        ctx = TrainingContext(model=model, epoch=1, step=4, logs={"loss": 2.0})
        health = HealthCheck(action="record")
        health._report(ctx, "loss_spike", "loss increased")

        assert health.issues[0]["kind"] == "loss_spike"
        assert health.issues[0]["message"] == "loss increased"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
