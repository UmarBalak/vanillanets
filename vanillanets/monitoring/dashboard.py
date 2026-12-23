"""Inline training dashboard for IPython kernels."""

import math
import sys
import time
from html import escape


def architecture(model):
    names = []
    for layer in model.layers:
        weights = getattr(layer, "weights", None)
        name = type(layer).__name__
        if weights is not None and weights.ndim == 2:
            if not names:
                names.append(f"Input {weights.shape[0]}")
            name = f"{name.removesuffix('Layer')} {weights.shape[1]}"
        names.append(name)
    return " → ".join(names)


def chart(name, training, validation, steps):
    series = [[(x, y) for x, y in points if math.isfinite(y)] for points in (training, validation)]
    values = [y for points in series for _, y in points]
    if not values:
        return ""
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 0.01, high + 0.01
    end = max(steps, *(x for points in series for x, _ in points))
    def position(x, y):
        return 60 + 336 * (x - 1) / max(1, end - 1), 16 + 125 * (high - y) / (high - low)

    parts = [f'<div style="flex:1;min-width:280px"><b>{escape(name.capitalize())}</b>',
             '<svg viewBox="0 0 410 172" width="100%" fill="currentColor" font-size="11">']
    for tick in (low, (high + low) / 2, high):
        _, y = position(1, tick)
        label = f"{tick:.1%}" if name == "accuracy" else f"{tick:.3g}"
        parts.append(f'<text x="1" y="{y+4}">{label}</text><path d="M60 {y}H396" stroke="currentColor" opacity=".18"/>')
    for points, color, kind in zip(series, ("#099ca8", "#e28b34"), ("Training", "Validation")):
        coords = [position(x, y) for x, y in points]
        line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
        for (x, y), (step, value) in zip(coords, points):
            if kind == "Validation" or step == points[-1][0]:
                parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>{kind} step {step}: {value:.5g}</title></circle>')
    parts.append(f'<text x="60" y="163">1</text><text x="396" y="163" text-anchor="end">Step {end}</text></svg></div>')
    return "".join(parts)


def table(headers, rows):
    cells = []
    for i, row in enumerate([headers, *rows]):
        tag = "td" if i else "th"
        cells.append("<tr>" + "".join(f'<{tag} style="padding:4px 12px;text-align:left">{escape(str(v))}</{tag}>' for v in row) + "</tr>")
    return '<table style="font-variant-numeric:tabular-nums">' + "".join(cells) + "</table>"


def dashboard(network, presentation, summary=None, inspection=None):
    p = presentation
    title = summary.title if summary else f"VanillaNets   /   Step {p.run_step} of {p.total_steps}"
    rows = summary.readings if summary else p.metric_rows()
    columns = list(dict.fromkeys(key for _, row in rows for key in row))
    parts = [f'<section style="font:14px/1.5 system-ui;padding:12px"><h2>{escape(title)}</h2>',
             f'<p>{escape(network)}</p>', table(["Results" if summary else "Metrics", *columns],
             [[label, *(row.get(key, "") for key in columns)] for label, row in rows])]
    if summary:
        parts.append(f"<p>{escape(summary.duration)} · {escape(summary.timing)}</p>")
    if p and p.loss_history:
        val = dict(p.validation_trends)
        training = "Training (20-batch EMA)" if p.smoothed else "Training"
        parts.append(f'<p><b style="color:#099ca8">{training}</b> &nbsp; <b style="color:#e28b34">{"Validation" if val else ""}</b></p><div style="display:flex;gap:16px;flex-wrap:wrap">')
        for name, points in (("loss", p.loss_history), *p.extra_trends):
            parts.append(chart(name, points, val.get(name, ()), p.total_steps))
        parts.append("</div>")
    if p and p.layer_rows:
        parts.append(f"<h4>Layer diagnostics · step {p.layer_step}</h4>")
        parts.append(table(p.layer_columns, p.layer_rows))
    if p and p.observation_details:
        parts.append("<details><summary>Tensor statistics and timing</summary>")
        parts.extend(f"<p>{escape(line)}</p>" for line in p.observation_details)
        parts.append("</details>")
    if inspection:
        from .renderers import _inspection_sections
        if inspection.prediction:
            sample = inspection.prediction
            parts.append(f"<h4>Step {inspection.step} · first example · target {sample.target}</h4>")
            for label, value in sample.ranked:
                parts.append(f'<div>Class {label} &nbsp; <progress max="1" value="{value}"></progress> {value:.2%}</div>')
        details = "\n".join(line for _, line in _inspection_sections(inspection))
        parts.append(f'<details><summary>Inspect update {inspection.step}</summary><pre style="white-space:pre-wrap">{escape(details)}</pre></details>')
    notes = summary.notes if summary else [issue["label"] for issue in p.health]
    parts.extend(f"<p>{escape(note)}</p>" for note in notes)
    return "".join(parts) + "</section>"


def notebook_active():
    ipython = sys.modules.get("IPython")
    shell = getattr(ipython, "get_ipython", lambda: None)()
    return getattr(shell, "kernel", None) is not None


class Dashboard:
    def __init__(self, model):
        self.network = architecture(model) + "   /   " + type(model.optimizer).__name__
        self.last = 0
        self.inspection = None
        self.handle = None

    def show_inspection(self, report, *, pause=True):
        from .renderers import InspectionAction
        self.inspection = report
        return InspectionAction.CONTINUE

    def render(self, presentation, summary=None):
        if not summary and time.monotonic() - self.last < 0.25:
            return
        self.last = time.monotonic()
        markup = dashboard(self.network, presentation, summary, self.inspection)
        from IPython.display import HTML, display
        if self.handle is None:
            self.handle = display(HTML(markup), display_id=True)
        else:
            self.handle.update(HTML(markup))

    def stop(self):
        pass

    def finish(self, lines, *, presentation=None):
        self.render(presentation, lines)
