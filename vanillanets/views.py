"""Local training views and optional plotting helpers.

``ConsoleMonitor`` and ``Dashboard`` use only the Python standard library and
NumPy. Plot helpers import matplotlib lazily, so importing VanillaNets never
requires the optional ``plots`` extra.
"""

import json
import math
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from vanillanets.callbacks import Callback, TrainingContext


def _json_safe(value):
    """Convert NumPy scalars and arrays into values accepted by JSON."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class ConsoleMonitor(Callback):
    """Print compact ANSI-coloured epoch progress lines.

    Parameters
    ----------
    every : int, optional
        Emit every nth epoch.
    stream : file-like object, optional
        Output destination. Defaults to standard output.
    color : bool, optional
        Turn ANSI styling on or off. Disable it when saving output to a file.
    """

    def __init__(self, every=1, stream=None, color=True):
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("every must be a positive integer")
        self.every = every
        self.stream = stream
        self.color = bool(color)

    def _style(self, value, code):
        return f"\033[{code}m{value}\033[0m" if self.color else value

    def on_epoch_end(self, ctx: TrainingContext):
        if ctx.epoch % self.every:
            return
        logs = ctx.logs
        line = self._style(f"epoch {ctx.epoch}", "1;36")
        if "loss" in logs:
            line += f"  loss={float(logs['loss']):.5f}"
        for name in ctx.model.metrics:
            if name in logs:
                line += f"  {name}={float(logs[name]):.5f}"
        if "val_loss" in logs and logs["val_loss"] is not None:
            line += f"  val_loss={float(logs['val_loss']):.5f}"
        if "lr" in logs:
            line += self._style(f"  lr={float(logs['lr']):.3g}", "2")

        if self.stream is None:
            print(line)
        else:
            self.stream.write(line + "\n")
            flush = getattr(self.stream, "flush", None)
            if flush is not None:
                flush()


class Dashboard(Callback):
    """A local SSE dashboard served only on ``127.0.0.1``.

    The dashboard is a callback and starts when training starts. It can also
    be used independently with :meth:`start` and :meth:`publish`. The inline
    HTML uses SVG and vanilla JavaScript; :meth:`save_run` writes a standalone
    replay page that needs no running server.
    """

    def __init__(self, port=0, *, host="127.0.0.1", max_events=2_000):
        if host != "127.0.0.1":
            raise ValueError("Dashboard only binds to 127.0.0.1")
        if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
            raise ValueError("port must be an integer in [0, 65535]")
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self.host = host
        self.port = port
        self.max_events = max_events
        self.events = []
        self._lock = threading.RLock()
        self._subscribers = set()
        self._server = None
        self._thread = None

    @property
    def running(self):
        return self._server is not None

    @property
    def url(self):
        if self._server is None:
            return None
        return f"http://{self.host}:{self._server.server_port}"

    def _broadcast(self, event):
        for subscriber in tuple(self._subscribers):
            try:
                subscriber.put_nowait(event)
            except queue.Full:
                pass

    def publish(self, event):
        """Record and send an event to all connected browser clients."""
        safe_event = _json_safe(event)
        with self._lock:
            self.events.append(safe_event)
            if len(self.events) > self.max_events:
                del self.events[: len(self.events) - self.max_events]
            self._broadcast(safe_event)

    @staticmethod
    def _event_bytes(event):
        payload = json.dumps(event, separators=(",", ":"), allow_nan=False)
        return f"data: {payload}\n\n".encode("utf-8")

    def _html(self, *, replay):
        with self._lock:
            events = list(self.events) if replay else []
        event_json = json.dumps(events, separators=(",", ":")).replace("</", "<\\/")
        live_script = "" if replay else """
const stream = new EventSource('/events');
stream.onopen = () => document.querySelector('#status').textContent = 'Live';
stream.onmessage = e => apply(JSON.parse(e.data));
stream.onerror = () => document.querySelector('#status').textContent = 'Reconnecting…';
"""
        return f"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VanillaNets Dashboard</title>
<style>body{{font:14px system-ui,sans-serif;margin:2rem;max-width:850px;color:#172033}}svg{{width:100%;height:280px;border:1px solid #d7dce5;border-radius:8px}}#status{{color:#52606d}}.value{{font-weight:600}}</style>
<h1>VanillaNets Dashboard</h1><p id="status">{'Replay' if replay else 'Connecting…'}</p>
<p>Epoch: <span id="epoch">—</span> &nbsp; Loss: <span id="loss">—</span></p>
<svg viewBox="0 0 800 280" role="img" aria-label="Loss history"><polyline id="loss-line" fill="none" stroke="#0a74da" stroke-width="3" points=""/></svg>
<script>
const replay = {event_json}; const points = [];
function apply(event) {{
  if (event.epoch !== undefined) document.querySelector('#epoch').textContent = event.epoch;
  if (event.logs && event.logs.loss !== undefined) {{
    const loss = Number(event.logs.loss); document.querySelector('#loss').textContent = loss.toFixed(6); points.push(loss);
    const lo = Math.min(...points), hi = Math.max(...points), range = hi - lo || 1;
    const coords = points.map((v, i) => `${{i * 800 / Math.max(points.length - 1, 1)}},${{260 - 240 * (v - lo) / range}}`).join(' ');
    document.querySelector('#loss-line').setAttribute('points', coords);
  }}
}}
replay.forEach(apply);
{live_script}
</script>"""

    def start(self):
        """Start the local server, returning this dashboard's URL."""
        if self._server is not None:
            return self.url
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format, *_args):
                return

            def _send_html(self, content):
                encoded = content.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/":
                    self._send_html(dashboard._html(replay=False))
                    return
                if path == "/run.html":
                    self._send_html(dashboard._html(replay=True))
                    return
                if path != "/events":
                    self.send_error(404)
                    return

                subscriber = queue.Queue(maxsize=100)
                with dashboard._lock:
                    dashboard._subscribers.add(subscriber)
                    history = list(dashboard.events)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    self.wfile.write(b": connected\n\n")
                    for event in history:
                        self.wfile.write(dashboard._event_bytes(event))
                    self.wfile.flush()
                    while True:
                        try:
                            event = subscriber.get(timeout=15)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if event is None:
                            break
                        self.wfile.write(dashboard._event_bytes(event))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with dashboard._lock:
                        dashboard._subscribers.discard(subscriber)

        class LocalServer(ThreadingHTTPServer):
            allow_reuse_address = True

        self._server = LocalServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def close(self):
        """Stop the local server and release all waiting SSE clients."""
        if self._server is None:
            return
        with self._lock:
            for subscriber in self._subscribers:
                try:
                    subscriber.put_nowait(None)
                except queue.Full:
                    pass
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)
        self._server = None
        self._thread = None

    stop = close

    def save_run(self, path):
        """Write the current dashboard history as a standalone ``run.html`` replay."""
        output_path = Path(path)
        if output_path.suffix.lower() != ".html":
            output_path = output_path.with_suffix(".html")
        output_path.write_text(self._html(replay=True), encoding="utf-8")
        return output_path

    def on_train_begin(self, _ctx: TrainingContext):
        self.start()

    def on_epoch_end(self, ctx: TrainingContext):
        self.publish({"epoch": ctx.epoch, "step": ctx.step, "logs": dict(ctx.logs)})

    def on_train_end(self, ctx: TrainingContext):
        self.publish({"event": "train_end", "epoch": ctx.epoch, "step": ctx.step})


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plot helpers require matplotlib. Install it with `pip install vanillanets[plots]`."
        ) from exc
    return plt


def plot_history(history, *, metric="loss", ax=None):
    """Plot an epoch-level loss, learning-rate, or metric history."""
    plt = _pyplot()
    data = history.to_dict() if hasattr(history, "to_dict") else history
    epochs = data["epochs"]
    if metric in data:
        values = data[metric]
    elif metric.startswith("val_") and metric[4:] in data.get("val_metrics", {}):
        values = data["val_metrics"][metric[4:]]
    elif metric in data.get("metrics", {}):
        values = data["metrics"][metric]
    else:
        raise ValueError(f"Unknown history metric: {metric!r}")
    target = ax if ax is not None else plt.subplots()[1]
    target.plot(epochs, values, marker="o", label=metric)
    target.set(xlabel="epoch", ylabel=metric, title=f"{metric} history")
    target.grid(alpha=0.25)
    target.legend()
    return target


def plot_weights(model, *, axes=None):
    """Visualize every trainable layer's weight matrix."""
    plt = _pyplot()
    layers = [layer for layer in model.layers if hasattr(layer, "weights")]
    if not layers:
        raise ValueError("model has no trainable layers")
    if axes is None:
        _, axes = plt.subplots(1, len(layers), squeeze=False)
        axes = axes[0]
    axes = np.atleast_1d(axes)
    if len(axes) < len(layers):
        raise ValueError("not enough axes for the model's trainable layers")
    for index, layer in enumerate(layers):
        image = axes[index].imshow(layer.weights, aspect="auto", cmap="coolwarm")
        axes[index].set(title=f"Layer {index} weights", xlabel="neurons", ylabel="inputs")
        axes[index].figure.colorbar(image, ax=axes[index])
    return axes[: len(layers)]


def plot_decision_boundary(model, X, y, *, resolution=200, ax=None):
    """Plot a 2-D classifier's predicted regions and labelled samples."""
    plt = _pyplot()
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must have shape (n_samples, 2) for a decision-boundary plot")
    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    x0_min, x0_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x1_min, x1_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x0_min, x0_max, resolution), np.linspace(x1_min, x1_max, resolution)
    )
    predictions = model.predict(np.c_[xx.ravel(), yy.ravel()])
    labels = (
        (predictions.reshape(-1) > 0.5).astype(int)
        if predictions.shape[1] == 1
        else np.argmax(predictions, axis=1)
    )
    y_labels = np.argmax(y, axis=1) if y.ndim == 2 and y.shape[1] > 1 else y.reshape(-1)
    target = ax if ax is not None else plt.subplots()[1]
    target.contourf(xx, yy, labels.reshape(xx.shape), alpha=0.28, cmap="coolwarm")
    target.scatter(X[:, 0], X[:, 1], c=y_labels, cmap="coolwarm", edgecolors="black")
    target.set(xlabel="feature 1", ylabel="feature 2", title="Decision boundary")
    return target
