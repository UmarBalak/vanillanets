"""Publish bounded numeric snapshots to the linked VS Code terminal."""

import json
import math
import os
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from .events import json_safe
from .presenters import _diagnostic_action


class EditorPanel:
    def __init__(self, directory, model, pipeline):
        self.path = Path(directory)
        self.pipeline = pipeline
        self.last = 0
        self.epochs = deque(maxlen=1000)
        self.best = {}
        self.inspections = deque(maxlen=24)
        self.optimizer = type(model.optimizer).__name__
        self.network = []
        for layer in model.layers:
            weights = getattr(layer, "weights", None)
            biases = getattr(layer, "biases", None)
            self.network.append({
                "name": type(layer).__name__.removesuffix("Layer"),
                "shape": weights.shape if weights is not None else [],
                "count": sum(t.size for t in (weights, biases) if t is not None),
            })

    def epoch(self, number, snapshot):
        validation = dict(snapshot.validation_metrics)
        self.epochs.append([number, dict(snapshot.training_metrics), validation])
        for key in ("loss", "accuracy"):
            value = validation.get(key)
            if value is None or not math.isfinite(value):
                continue
            previous = self.best.get(key)
            if not previous or (value < previous[1] if key == "loss" else value > previous[1]):
                self.best[key] = [number, value]

    def inspect(self, report, ctx, image_shape):
        item = asdict(report)
        item["gradientTrace"] = report.gradient_trace()
        if image_shape and ctx.batch[0][0].size == math.prod(image_shape):
            item["image"] = ctx.batch[0][0].reshape(image_shape).tolist()
        if report.prediction and 1 < ctx.logs["output"].shape[1] <= 100:
            item["probabilities"] = ctx.logs["output"][0].tolist()
        self.inspections.append(item)

    def render(self, p, summary=None, *, force=False, resume_key=None):
        if not force and not summary and time.monotonic() - self.last < 0.25:
            return
        self.last = time.monotonic()
        snapshot = self.pipeline.latest_snapshot
        frame = {
            "focused": bool(p and p.focused),
            "activationNote": p.activation_note if p else "",
            "run": snapshot.run_id if snapshot else "",
            "title": summary.title if summary else "Training",
            "paused": resume_key is not None,
            "resumeKey": resume_key,
            "duration": summary.duration if summary else "",
            "timing": summary.timing if summary else "",
            "step": p.run_step if p else 0,
            "total": p.total_steps if p else 0,
            "epoch": p.run_epoch if p else 0,
            "eta": p.eta if p and not summary else None,
            "rows": summary.readings if summary else p.metric_rows(),
            "epochs": list(self.epochs),
            "best": self.best,
            "training": dict(loss=p.loss_history, **dict(p.extra_trends)) if p else {},
            "validation": dict(p.validation_trends) if p else {},
            "smoothed": bool(p and p.smoothed),
            "network": self.network,
            "optimizer": self.optimizer,
            "layers": [layer.to_dict() for layer in self.pipeline.latest_layers],
            "inspections": list(self.inspections),
            "findings": [dict(f.to_dict(), action=_diagnostic_action(f.code)) for f in self.pipeline.findings],
        }
        temp = self.path / f"{os.getpid()}.tmp"
        try:
            try:
                payload = json.dumps(frame, allow_nan=False)
            except (TypeError, ValueError):
                payload = json.dumps(json_safe(frame), allow_nan=False)
            temp.write_text(payload, encoding="utf8")
            # A Windows reader can briefly lock the destination. Ordinary live
            # frames are superseded, but the last and paused frames must stick.
            delays = iter((0.005, 0.015, 0.03, 0.06) if summary or resume_key else ())
            while True:
                try:
                    temp.replace(self.path / "frame")
                    break
                except PermissionError:
                    delay = next(delays, None)
                    if delay is None:
                        raise
                    time.sleep(delay)
        except OSError:
            # The editor can be closed independently of training.
            return
