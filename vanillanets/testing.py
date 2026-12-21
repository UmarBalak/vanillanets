"""Gradient checking utilities for verifying analytical backpropagation."""

import numpy as np


def _snapshot_caches(model):
    attrs = ("inputs", "output", "dinputs", "dweights", "dbiases")
    missing = object()
    saved = []
    for layer in model.layers:
        entry = {}
        for attr in attrs:
            entry[attr] = getattr(layer, attr, missing)
        saved.append(entry)
    return saved, missing


def _restore_caches(model, saved, missing):
    for layer, entry in zip(model.layers, saved):
        for attr, val in entry.items():
            if val is missing:
                if hasattr(layer, attr):
                    delattr(layer, attr)
            else:
                setattr(layer, attr, val)


def _forward_loss(model, X, y):
    inp = X
    for layer in model.layers:
        layer.forward(inp)
        inp = layer.output
    return float(model.loss.calculate(inp, y))


def check_gradients(model, X, y, *, epsilon=1e-5, rtol=1e-5):
    """Compare analytical and central-difference gradients on all DenseLayers.

    Does not mutate weights, biases, optimizer state, or leave probe caches
    behind on the model layers.
    """
    saved, missing = _snapshot_caches(model)
    try:
        # Analytic forward + backward pass.
        inp = X
        for layer in model.layers:
            layer.forward(inp)
            inp = layer.output

        if model.softmax_classifier_output is not None:
            model.softmax_classifier_output.backward(inp, y)
            dinputs = model.softmax_classifier_output.dinputs
            layers_to_backprop = model.layers[:-1]
        else:
            model.loss.backward(inp, y)
            dinputs = model.loss.dinputs
            layers_to_backprop = model.layers

        for layer in reversed(layers_to_backprop):
            layer.backward(dinputs)
            dinputs = layer.dinputs

        analytic = {
            idx: (layer.dweights.copy(), layer.dbiases.copy())
            for idx, layer in enumerate(model.layers)
            if hasattr(layer, "weights")
        }

        layer_reports = {}
        max_rel_err = 0.0

        for idx, (dw_analytic, db_analytic) in analytic.items():
            layer = model.layers[idx]

            dw_num = np.zeros_like(layer.weights)
            it = np.nditer(layer.weights, flags=["multi_index"])
            while not it.finished:
                mi = it.multi_index
                orig = layer.weights[mi]
                layer.weights[mi] = orig + epsilon
                loss_plus = _forward_loss(model, X, y)
                layer.weights[mi] = orig - epsilon
                loss_minus = _forward_loss(model, X, y)
                layer.weights[mi] = orig
                dw_num[mi] = (loss_plus - loss_minus) / (2.0 * epsilon)
                it.iternext()

            db_num = np.zeros_like(layer.biases)
            it = np.nditer(layer.biases, flags=["multi_index"])
            while not it.finished:
                mi = it.multi_index
                orig = layer.biases[mi]
                layer.biases[mi] = orig + epsilon
                loss_plus = _forward_loss(model, X, y)
                layer.biases[mi] = orig - epsilon
                loss_minus = _forward_loss(model, X, y)
                layer.biases[mi] = orig
                db_num[mi] = (loss_plus - loss_minus) / (2.0 * epsilon)
                it.iternext()

            w_denom = np.maximum(np.abs(dw_analytic) + np.abs(dw_num), 1e-12)
            b_denom = np.maximum(np.abs(db_analytic) + np.abs(db_num), 1e-12)
            w_rel = float(np.max(np.abs(dw_analytic - dw_num) / w_denom))
            b_rel = float(np.max(np.abs(db_analytic - db_num) / b_denom))
            layer_max = max(w_rel, b_rel)
            max_rel_err = max(max_rel_err, layer_max)
            layer_reports[idx] = {
                "weight_relative_error": w_rel,
                "bias_relative_error": b_rel,
                "passed": layer_max < rtol,
            }

        return {
            "max_relative_error": max_rel_err,
            "passed": max_rel_err < rtol,
            "layers": layer_reports,
        }
    finally:
        _restore_caches(model, saved, missing)
