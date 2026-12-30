"""Inline training dashboard for IPython kernels."""

from collections import deque
import math
import sys
import time
from html import escape
from uuid import uuid4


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
    log = name == "loss" and low > 0 and high >= 20 * low
    if log:
        low, high = math.log(low), math.log(high)
    if low == high:
        low, high = low - 0.01, high + 0.01
    end = max(steps, *(x for points in series for x, _ in points))
    def position(x, y):
        return 60 + 336 * (x - 1) / max(1, end - 1), 16 + 125 * (high - y) / (high - low)

    scale = " · log scale" if log else ""
    parts = [f'<div class="vn-chart"><b>{escape(name.capitalize())}{scale}</b>',
             '<svg viewBox="0 0 410 172" width="100%" fill="currentColor" font-size="11">']
    for tick in (low, (high + low) / 2, high):
        _, y = position(1, tick)
        if log:
            tick = math.exp(tick)
        label = f"{tick:.1%}" if name == "accuracy" else f"{tick:.3g}"
        parts.append(f'<text x="1" y="{y+4}">{label}</text><path d="M60 {y}H396" stroke="currentColor" opacity=".18"/>')
    for points, color, kind in zip(series, ("var(--train, currentColor)", "var(--val, currentColor)"), ("Training", "Validation")):
        coords = [position(x, math.log(y) if log else y) for x, y in points]
        line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for (x, y), (step, value) in zip(coords, points):
            if step == points[-1][0] or (kind == "Validation" and len(points) <= 64):
                parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>{kind} step {step}: {value:.5g}</title></circle>')
    parts.append(f'<text x="60" y="163">1</text><text x="396" y="163" text-anchor="end">Step {end}</text></svg></div>')
    return "".join(parts)


def table(headers, rows):
    cells = []
    for i, row in enumerate([headers, *rows]):
        tag = "td" if i else "th"
        cells.append("<tr>" + "".join(f'<{tag} class="vn-cell">{escape(str(v))}</{tag}>' for v in row) + "</tr>")
    return '<div class="vn-scroll"><table>' + "".join(cells) + "</table></div>"


_STYLE = """
<style>
.vn-run{
 --line:color-mix(in srgb,currentColor 19%,transparent);
 --soft:color-mix(in srgb,currentColor 5%,transparent);
 --muted:color-mix(in srgb,currentColor 90%,transparent);
 --accent:var(--vscode-textLink-foreground,var(--colab-link-color,var(--jp-brand-color1,LinkText)));
 --train:color-mix(in srgb,var(--accent) 65%,currentColor);
 --val:color-mix(in srgb,var(--vscode-charts-orange,var(--jp-warn-color1,currentColor)) 55%,currentColor);
 background:transparent;color:var(--colab-primary-text-color,var(--vscode-editor-foreground,inherit));
 font:14px/1.5 var(--vscode-font-family,var(--jp-ui-font-family,system-ui)),sans-serif;
 font-variant-numeric:tabular-nums;white-space:normal;
 box-sizing:border-box;width:100%;min-width:0;border:1px solid var(--line);border-radius:8px;
 padding:12px;max-width:1100px;overflow-wrap:anywhere}
.vn-widget,.vn-widget .widget-html,.vn-widget .widget-html-content,.vn-widget .widget-tab,
.vn-widget .widget-tab-contents{min-width:0;max-width:100%;width:100%;box-sizing:border-box}
.vn-widget{
 --vn-ink:var(--colab-primary-text-color,var(--vscode-editor-foreground,inherit));
 --vn-rule:color-mix(in srgb,currentColor 19%,transparent);
 color:var(--vn-ink)!important}
.vn-widget :is(.widget-tab,.widget-tab-bar,.lm-TabBar,.p-TabBar,.widget-tab-contents,
 .lm-TabPanel-stackedPanel,.p-TabPanel-stackedPanel,.lm-TabBar-content,.p-TabBar-content){
 color:inherit!important;background:transparent!important;border-color:var(--vn-rule)!important}
.vn-widget :is(.lm-TabBar-content,.p-TabBar-content){overflow-x:auto}
.vn-widget :is(.lm-TabBar-tab,.p-TabBar-tab,.widget-tab-bar li){
 min-width:max-content;color:inherit!important;opacity:1!important;
 background:transparent!important;border-color:transparent!important}
.vn-widget :is(.lm-TabBar-tabLabel,.p-TabBar-tabLabel,.widget-tab-bar li span){
 color:inherit!important;opacity:1!important}
.vn-widget :is(.lm-TabBar-tab,.p-TabBar-tab,.widget-tab-bar li):is(:hover,.lm-mod-current,.p-mod-current,[aria-selected=true]){
 background:color-mix(in srgb,currentColor 8%,transparent)!important}
.vn-widget :is(.lm-mod-current,.p-mod-current,[aria-selected=true]){
 font-weight:600;box-shadow:inset 0 -2px currentColor}
.vn-widget :is(.lm-TabBar-tab,.p-TabBar-tab,.widget-tab-bar li):focus-visible{
 outline:2px solid currentColor;outline-offset:-3px}
.vn-run.vn-panel{padding:4px;border:0}
.vn-run .vn-key{display:inline-block;width:24px;vertical-align:middle;margin-right:6px;border-top:3px solid var(--train)}
.vn-run .vn-key.vn-val{border-top:3px dashed var(--val)}
.vn-run .vn-sample{display:flex;gap:16px;align-items:center;margin:12px 0}
.vn-run .vn-sample svg{flex:none}
.vn-run .vn-chart polyline:nth-of-type(2){stroke-dasharray:5 3}
.vn-run .vn-row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.vn-run .vn-title{font-size:18px;letter-spacing:-.4px;color:inherit}
.vn-run .vn-sub{color:var(--muted);font-size:13px;margin:6px 0}
.vn-run .vn-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:12px}
.vn-run .vn-chart,.vn-run details,.vn-run .vn-box{padding:12px;background:var(--soft);border-radius:9px;margin:8px 0}
.vn-run .vn-chart svg{display:block;margin-top:6px;max-width:100%;height:auto}
.vn-run .vn-chart text{fill:currentColor;font:12px system-ui}
.vn-run .vn-track{background:var(--line);border-radius:6px;height:6px;margin:10px 0;overflow:hidden}
.vn-run .vn-track div{background:var(--train);height:100%}
.vn-run .vn-scroll{overflow:auto;max-width:100%;margin:10px 0}
.vn-run table{width:100%;border-collapse:collapse;color:inherit;font:inherit;white-space:nowrap}
.vn-run table tr{background:transparent}
.vn-run table .vn-cell{text-align:right;border:0;border-bottom:1px solid var(--line);padding:7px 10px;color:inherit}
.vn-run table .vn-cell:first-child{text-align:left;font-weight:600}
.vn-run table th.vn-cell{background:var(--soft);font-size:12px;white-space:normal;overflow-wrap:normal}
.vn-run summary{cursor:pointer;font-weight:600;color:inherit}
.vn-run .vn-code{font:13px/1.6 ui-monospace,monospace;white-space:pre-wrap;margin:8px 0}
.vn-run .vn-tabs{display:flex;flex-wrap:wrap;margin-top:14px;align-items:center;gap:4px}
.vn-run .vn-tabs>input{position:absolute;opacity:0;width:1px;height:1px}
.vn-run .vn-tabs>label{cursor:pointer;padding:6px 10px;font-weight:600;color:var(--muted);border-radius:7px}
.vn-run .vn-tabs>input:focus-visible+label{outline:2px solid var(--train)}
.vn-run .vn-tabs>input:checked+label{background:var(--soft);color:inherit;box-shadow:inset 0 -2px var(--train)}
.vn-run .vn-page{display:none;order:1;width:100%;min-width:0;border-top:1px solid var(--line);padding-top:10px}
.vn-run .vn-tabs>input:checked+label+.vn-page{display:block}
</style>
"""


def _guide(label):
    topic = label.split()[0]
    text = {
        "Overview": "Loss measures prediction error. Compare completed epochs on training and validation data. "
                    "A single high batch loss can come from harder examples.",
        "Network": "The first output dimension counts examples. Activation RMS measures typical output size. "
                   "Input gradient RMS measures the signal sent to the previous layer. Compare several samples.",
        "Inspector": "The prediction is for one example. Each example contributes to the batch gradient. "
                     "Adam also uses moving averages, so the sign of one gradient alone cannot predict the update.",
        "Diagnostics": "Check whether a finding repeats and whether validation results worsen before changing settings.",
    }[topic]
    return f'<details><summary>How to read {topic}</summary>{text}</details>'


def _tabs(views):
    # Separate radio groups for independent fits in the same document.
    group = "vn-" + uuid4().hex
    parts = ['<div class="vn-tabs">']
    for i, (label, content) in enumerate(views):
        key = f"{group}-{i}"
        checked = " checked" if not i else ""
        parts.append(f'<input type="radio" id="{key}" name="{group}"{checked}>'
                     f'<label for="{key}">{escape(label)}</label><div class="vn-page">{_guide(label)}{content}</div>')
    return "".join(parts) + "</div>"


def _overview(p, rows):
    columns = list(dict.fromkeys(key for _, row in rows for key in row))
    result = table(["Split", *columns], [
        [label, *(row.get(key, "—") for key in columns)] for label, row in rows
    ]) if rows else ""
    if not p or not p.loss_history:
        return result
    val = dict(p.validation_trends)
    training = "Training · 20-batch EMA" if p.smoothed else "Training"
    result += f'<div class="vn-row"><b><span class="vn-key"></span>{training}</b>'
    if val:
        result += '<b><span class="vn-key vn-val"></span>Validation · per epoch</b>'
    result += '</div><div class="vn-grid">'
    extra = () if p.focused else p.extra_trends
    for name, points in (("loss", p.loss_history), *extra):
        result += chart(name, points, val.get(name, ()), p.total_steps)
    result += "</div>"
    if p.smoothed:
        result += '<div class="vn-sub">Training curves smooth batch values. Tables show measured values.</div>'
    return result


def _update(report):
    w = report.weight
    if not w:
        return "No finite matrix-weight gradient available"
    return (f'Layer {w.layer} · W[{w.coord[0]}, {w.coord[1]}] &nbsp; '
            f'{w.before:.6g} → <b>{w.after:.6g}</b> &nbsp; ({w.delta:+.5g})')


def _thumbnail(example, shape):
    """Bound the number of SVG cells even for large flattened images."""
    if not shape or example.size != math.prod(shape):
        return ""
    import numpy as np
    pixels = example.reshape(shape)
    if not np.isfinite(pixels).all():
        return ""
    stride = math.ceil(max(shape) / 16)
    pixels = pixels[::stride, ::stride].astype(float)
    pixels -= pixels.min()
    pixels /= pixels.max() or 1
    height, width = pixels.shape
    cells = "".join(f'<rect x="{x}" y="{y}" width="1" height="1" opacity="{v:.2f}"/>'
                    for (y, x), v in np.ndenumerate(pixels) if v)
    return (f'<svg viewBox="0 0 {width} {height}" width="72" height="72" fill="currentColor" '
            f'shape-rendering="crispEdges"><title>First input · normalized preview</title>{cells}</svg>')


def _inspection_body(report, preview):
    from .renderers import _weight_arithmetic
    parts = [f'<summary>Training step {report.step}'
             f' &nbsp; · &nbsp; Batch loss {report.loss:.5g}</summary>']
    sample = report.prediction
    parts.append(f'<div class="vn-sample">{preview}')
    if sample:
        parts.append(f'<div><b>Predicted {sample.predicted} · Target {sample.target}</b>'
                     f'<div>First example · Target probability {sample.target_probability:.2%}</div></div></div>')
        for label, value in sample.ranked:
            parts.append(f'<div class="vn-row">Class {label}<div class="vn-track" style="flex:1">'
                         f'<div style="width:{value:.3%}"></div></div>{value:.2%}</div>')
        parts.append(f'Sample cross-entropy {sample.sample_loss:.5g}')
    else:
        target = f" · Target {report.target_value:.6g}" if report.target_value is not None else ""
        parts.append(f'<div>First example · first output <b>{report.output_value:.6g}</b>{target}</div></div>')
        if report.squared_error is not None:
            parts.append(f'<div>Sample squared error {report.squared_error:.5g}</div>')
    layers = table(["Layer", "Forward output shape", "Backward input gradient RMS"], [
        [f"{layer.index} {layer.name}", " × ".join(map(str, layer.shape)),
         "—" if layer.gradient_rms is None else f"{layer.gradient_rms:.5g}"]
        for layer in report.layers
    ])
    w = report.weight
    if w:
        scope = f"target column {w.target_column}" if w.target_column is not None else "weight matrix"
        parts.append(f'<b>{escape(report.optimizer)} update</b> · {_update(report)}'
                     f'<div class="vn-sub">Batch gradient {w.gradient:+.6g} · largest magnitude in {scope}</div>')
        # Reuse the optimizer arithmetic shown by the terminal.
        lines = [line.strip() for _, line in _weight_arithmetic(w)]
        parts.append('<details><summary>How this weight changed</summary>'
                     + escape(report.gradient_trace()) + '<div class="vn-code">'
                     + escape("\n".join(lines)) + '</div></details>')
    else:
        parts.append(_update(report))
    return ("".join(parts) + "<details><summary>Forward and backward passes</summary>"
            + layers + "</details>")


def _frame(network, presentation, summary, inspections, inspector):
    p = presentation
    title = summary.title if summary else "VanillaNets   Training"
    status = summary.duration if summary else (
        f"Epoch {p.run_epoch or p.epoch}/{p.total_epochs} · Step {p.run_step or p.step}/{p.total_steps}")
    parts = [_STYLE, '<section class="vn-run"><div class="vn-row">',
             f'<b class="vn-title">{escape(title)}</b><span>{escape(status)}</span></div>',
             f'<div class="vn-sub">{escape(network)}</div>']
    if not summary and p.total_steps:
        fraction = min(1, (p.run_step or p.step) / p.total_steps)
        parts.append(f'<div class="vn-track"><div style="width:{fraction:.2%}"></div></div>')
    notes = summary.notes if summary else [issue["label"] for issue in p.health]
    overview = _overview(p, summary.readings if summary else p.metric_rows())
    if p and p.focused and p.activation_note and not notes:
        overview += f'<div class="vn-box">{escape(p.activation_note)} ReLU maps nonpositive inputs to zero.</div>'
    if inspections:
        latest = inspections[-1][0]
        overview += f'<div class="vn-box"><b>Inspector · Step {latest.step}</b> · {_update(latest)}</div>'
    if notes:
        overview += f'<div class="vn-box" style="border-left:3px solid var(--val)">{escape(notes[0])}</div>'
    views = [("Overview", overview)]
    layers = ""
    if p and p.activation_note:
        layers += (f'<div class="vn-box">{escape(p.activation_note)} '
                   'ReLU maps nonpositive inputs to zero. A single batch cannot establish persistent inactivity.</div>')
    if p and p.layer_rows:
        readings = table(p.layer_columns, p.layer_rows)
        layers += f'<div class="vn-sub">Layer diagnostics · step {p.layer_step}</div>' + readings
    if p and p.observation_details:
        layers += ('<details><summary>Tensor statistics and timing</summary><div class="vn-code">'
                   + escape("\n".join(p.observation_details)) + '</div></details>')
    if not (p and p.layer_rows):
        layers += '<div class="vn-sub">No layer measurements available.</div>'
    views.append(("Network", layers))
    views.append((f"Inspector ({len(inspections)})", inspector or "No updates captured yet."))
    if summary:
        timing = summary.timing
    else:
        timing = f"Elapsed {p.elapsed:.1f}s" if p.elapsed is not None else status
        if p.eta is not None:
            timing += f" · Estimated remaining {p.eta:.1f}s"
    diagnostics = f'<div class="vn-box">{escape(timing)}</div>'
    diagnostics += "".join(f'<div class="vn-box">{escape(note)}</div>' for note in notes)
    if not notes:
        diagnostics += "No findings reported." if summary else "No recent findings reported."
    views.append(("Diagnostics", diagnostics))
    return "".join(parts), views


def _widgets():
    # Never require a widget manager for plain HTML notebooks.
    try:
        from ipywidgets import HTML, Tab, VBox
    except ImportError:
        return None
    return HTML, Tab, VBox


class _LiveTabs:
    """Keep the tab model and its browser-side selection alive across updates."""

    def __init__(self, widgets, header, views):
        HTML, Tab, VBox = widgets
        self.header = HTML()
        self.pages = [HTML() for _ in views]
        # A separate widget keeps open explanations stable while values refresh.
        pages = []
        for (label, _), page in zip(views, self.pages):
            guide = HTML(value='<section class="vn-run vn-panel">' + _guide(label) + '</section>')
            pages.append(VBox([guide, page]))
        self.tabs = Tab(children=pages)
        self.root = VBox([self.header, self.tabs])
        self.root.add_class("vn-widget")
        self.update(header, views)

    def update(self, header, views):
        self.header.value = header + "</section>"
        for i, (label, body) in enumerate(views):
            if self.tabs.get_title(i) != label:
                self.tabs.set_title(i, label)
            self.pages[i].value = '<section class="vn-run vn-panel">' + body + '</section>'


def notebook_active():
    ipython = sys.modules.get("IPython")
    shell = getattr(ipython, "get_ipython", lambda: None)()
    return getattr(shell, "kernel", None) is not None


class Dashboard:
    def __init__(self, model):
        self.network = architecture(model) + "   /   " + type(model.optimizer).__name__
        self.last = 0
        self.inspections = deque(maxlen=24)
        self.inspector = ""
        self.handle = None
        self.tabs = None

    def capture(self, report, batch, image_shape):
        preview = _thumbnail(batch[0][0], image_shape)
        self.inspections.append((report, _inspection_body(report, preview)))
        self.inspector = None

    def render(self, presentation, summary=None):
        if not summary and time.monotonic() - self.last < 0.25:
            return
        self.last = time.monotonic()
        if self.inspector is None:
            self.inspector = "".join(
                ("<details>" if i else "<details open>") + body + "</details>"
                for i, (_, body) in enumerate(reversed(self.inspections))
            )
        header, views = _frame(self.network, presentation, summary, self.inspections, self.inspector)
        from IPython.display import HTML, display
        if self.tabs is not None:
            # Colab can append another widget view on update_display_data.
            # Keep a single root for the entire run, including completion.
            self.tabs.update(header, views)
            return
        if self.handle is None and not summary:
            widgets = _widgets()
            if widgets:
                self.tabs = _LiveTabs(widgets, header, views)
                display(self.tabs.root)
                return
        markup = header + _tabs(views) + "</section>"
        if self.handle is None:
            self.handle = display(HTML(markup), display_id=True)
        else:
            self.handle.update(HTML(markup))

    def stop(self):
        pass

    def finish(self, lines, *, presentation=None):
        self.render(presentation, lines)
