"""Read-only inspection of one optimizer update."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from vanillanets.layers import DenseLayer
from vanillanets.losses import BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError
from vanillanets.optimizers import Adam, SGD


@dataclass(frozen=True)
class LayerReading:
    index: int
    name: str
    shape: tuple
    gradient_rms: Optional[float]


@dataclass(frozen=True)
class Prediction:
    target: int
    predicted: int
    target_probability: float
    sample_loss: float
    ranked: tuple


@dataclass(frozen=True)
class WeightUpdate:
    layer: int
    coord: Tuple[int, int]
    target_column: Optional[int]
    gradient: float
    before: float
    after: float
    lr: Optional[float]
    moments: Optional[Tuple[float, float, float]]
    momentum: Optional[Tuple[float, float]]

    @property
    def delta(self):
        return self.after - self.before


@dataclass(frozen=True)
class StepInspectionReport:
    step: int
    loss: float
    layers: Tuple[LayerReading, ...]
    prediction: Optional[Prediction]
    optimizer: str
    weight: Optional[WeightUpdate]
    output_value: float
    target_value: Optional[float] = None
    squared_error: Optional[float] = None
    gradient_terms: Optional[Tuple[float, float]] = None

    def gradient_trace(self):
        if not self.gradient_terms:
            return ""
        x, grad = self.gradient_terms
        contribution = x * grad
        amount = f"{contribution:+.5g}" if contribution else "0"
        return (f"First example: input {x:.5g} x output gradient {grad:.5g} = {amount}. "
                "DenseLayer.backward sums these contributions across the batch.")


class StepInspection:
    def __init__(self, ctx):
        model = ctx.model
        self.step = ctx.run_step
        self.loss = float(ctx.logs["loss"])
        self.optimizer = type(model.optimizer).__name__
        self.opt = model.optimizer
        self.output_value = float(np.asarray(ctx.logs["output"]).flat[0])
        self.layers = []
        self.prediction = None
        self.gradient_terms = self.target_value = self.squared_error = None
        output = ctx.logs["output"]
        targets = np.asarray(ctx.batch[1])
        if output.ndim == 2 and output.shape[1] == 1 and targets.ndim and np.size(targets[0]) == 1:
            self.target_value = float(np.ravel(targets[0])[0])
            if type(model.loss) is MeanSquaredError:
                error = self.output_value - self.target_value
                self.squared_error = error * error
            elif (type(model.loss) is BinaryCrossEntropy and self.target_value in (0, 1)
                  and 0 <= self.output_value <= 1):
                label = int(self.target_value)
                prob = self.output_value
                ranked = ((0, 1 - prob), (1, prob))
                loss = model.loss.explain(output[:1], targets[:1], 0)["loss"]
                self.prediction = Prediction(label, int(prob > .5), ranked[label][1], loss,
                                             ranked[::-1] if prob > .5 else ranked)
        for index, layer in enumerate(model.layers):
            source = layer
            if index == len(model.layers) - 1 and model.softmax_classifier_output is not None:
                source = model.softmax_classifier_output
            gradient = getattr(source, "dinputs", None)
            rms = None
            if gradient is not None and gradient.size:
                rms = np.sqrt(np.mean(np.square(gradient, dtype=float)))
            self.layers.append(LayerReading(index + 1, type(layer).__name__, layer.output.shape, rms))

        target = None
        if isinstance(model.loss, CategoricalCrossEntropy):
            first = targets[0]
            if np.size(first) == 1 or np.count_nonzero(first) == 1:
                target = int(np.ravel(first)[0]) if np.size(first) == 1 else int(np.argmax(first))
                explanation = model.loss.explain(output[:1], targets[:1], 0)
                top = np.argsort(-output[0], kind="stable")[:5]
                ranked = tuple((int(i), float(output[0, i])) for i in top)
                self.prediction = Prediction(target, int(np.argmax(output[0])), float(output[0, target]),
                                             explanation["loss"], ranked)

        self.weight = None
        for index in reversed(range(len(model.layers))):
            layer = model.layers[index]
            grad = getattr(layer, "dweights", None)
            if grad is None or grad.ndim != 2:
                continue
            candidates = grad
            column = target if target is not None and grad.shape[1] == output.shape[1] else None
            if column is not None:
                candidates = grad[:, column]
            finite = np.isfinite(candidates)
            if not finite.any():
                break
            flat = np.argmax(np.where(finite, np.abs(candidates), -np.inf))
            coord = (flat, column) if column is not None else np.unravel_index(flat, grad.shape)
            coord = (int(coord[0]), int(coord[1]))
            self.weight = (layer, index + 1, coord, column, float(grad[coord]), float(layer.weights[coord]))
            if type(layer) is DenseLayer:
                # Reuse the exact upstream derivative supplied by Model.fit.
                source = model.layers[index + 1] if index + 1 < len(model.layers) else model.loss
                if index + 2 == len(model.layers) and model.softmax_classifier_output is not None:
                    source = model.softmax_classifier_output
                self.gradient_terms = (float(layer.inputs[0, coord[0]]), float(source.dinputs[0, coord[1]]))
            self.momentum = None
            if type(self.opt) is SGD and self.opt.momentum:
                velocity = self.opt.monitoring_state(layer, "weights").get("weight_velocity")
                self.momentum = (self.opt.momentum, float(velocity[coord]) if velocity is not None else 0.)
            break

    def finish(self):
        update = None
        if self.weight is not None:
            layer, index, coord, column, gradient, before = self.weight
            moments = None
            if type(self.opt) is Adam:
                state = self.opt.monitoring_state(layer, "weights")
                t = self.opt.iterations
                moments = (state["weight_first_moment"][coord] / (1 - self.opt.beta_1 ** t),
                           state["weight_second_moment"][coord] / (1 - self.opt.beta_2 ** t),
                           self.opt.epsilon)
            lr = self.opt.current_learning_rate if type(self.opt) in (Adam, SGD) else None
            update = WeightUpdate(index, coord, column, gradient, before, float(layer.weights[coord]),
                                  lr, moments, self.momentum)
        return StepInspectionReport(self.step, self.loss, tuple(self.layers), self.prediction,
                                    self.optimizer, update, self.output_value, self.target_value,
                                    self.squared_error, self.gradient_terms)
