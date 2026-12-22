"""Rich and fallback terminal renderers for monitor presentations."""

import math
import shutil
import sys
from math import ceil
from typing import List, Optional, Tuple

from .presenters import MonitorPresentation

_CRITICAL_HEALTH_KINDS = {
    "nan",
    "inf",
    "non_finite",
    "nonfinite",
    "exploding_gradient",
    "diverged",
}

_LABEL_WIDTH = 13  # matches "Learning rate"
_COLUMN_GAP = 2    # Table.grid collapses horizontal padding to this exact width


class RichTerminalRenderer:
    """Render a monitor presentation using Rich's live display."""

    def __init__(self, stream=None):
        self.stream = stream
        self._live = None
        self._epoch_progress = None
        self._batch_progress = None
        self._epoch_task = None
        self._batch_task = None
        self._total_steps = 0
        self._last_batch_epoch: Optional[int] = None
        self._ascii_only = False

    def start(self, ctx, config) -> bool:
        self._total_steps = max(0, int(ctx.total_steps or 0))
        self._last_batch_epoch = None
        try:
            from rich.console import Console, Group
            from rich.live import Live
            from rich.progress import BarColumn, Progress, TextColumn
        except ImportError:
            return False

        target_stream = self.stream if self.stream is not None else sys.stdout
        _ensure_utf8_stream(target_stream)
        console = Console(file=target_stream)
        encoding = (console.encoding or "").lower().replace("-", "")
        self._ascii_only = encoding not in ("utf8", "utf16", "utf32")

        progress_columns = (
            TextColumn("[bold cyan]{task.description:<5}"),
            BarColumn(bar_width=None),
            TextColumn("{task.fields[label]}"),
        )
        self._epoch_progress = Progress(
            *progress_columns, expand=True, auto_refresh=False
        )
        self._batch_progress = Progress(
            *progress_columns, expand=True, auto_refresh=False
        )
        total_epochs = max(1, int(ctx.total_epochs or 1))
        batches = max(1, int(ctx.batches_per_epoch or 1))
        self._epoch_task = self._epoch_progress.add_task(
            "Epoch",
            total=float(total_epochs),
            completed=0.0,
            label=f"0/{ctx.total_epochs}",
        )
        self._batch_task = self._batch_progress.add_task(
            "Batch",
            total=batches,
            completed=0,
            label=f"0/{batches}",
        )

        initial_renderables = []
        if config.scope.epochs:
            initial_renderables.append(self._epoch_progress)
        if config.scope.batches and batches > 1:
            initial_renderables.append(self._batch_progress)
        initial_renderables.append("Preparing first training batch...")

        self._live = Live(
            Group(*initial_renderables),
            auto_refresh=False,
            refresh_per_second=config.refresh_per_second,
            transient=False,
            console=console,
        )
        self._live.start()
        return True

    def render(self, presentation: MonitorPresentation) -> None:
        if self._live is None:
            return
        self._live.update(self.render_panel(presentation), refresh=True)

    def render_panel(self, presentation: MonitorPresentation):
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        display_epoch = (
            presentation.run_epoch
            if presentation.run_epoch is not None
            else presentation.epoch
        )
        total_epochs = max(1, presentation.total_epochs)
        batches = max(1, presentation.batches)

        if presentation.show_epoch_progress:
            if presentation.kind == "epoch":
                epoch_completed = float(min(display_epoch, total_epochs))
            else:
                batch_frac = max(0.0, min(1.0, presentation.batch / batches))
                epoch_completed = min(
                    float(total_epochs),
                    max(0.0, (display_epoch - 1) + batch_frac),
                )
            self._epoch_progress.update(
                self._epoch_task,
                completed=epoch_completed,
                total=float(total_epochs),
                label=f"{display_epoch}/{presentation.total_epochs}",
            )

        if presentation.show_batch_progress:
            if self._last_batch_epoch != display_epoch:
                self._batch_progress.reset(
                    self._batch_task,
                    total=batches,
                    completed=0,
                    start=True,
                    label=f"0/{batches}",
                )
                self._last_batch_epoch = display_epoch
            clamped_batch = max(0, min(presentation.batch, batches))
            self._batch_progress.update(
                self._batch_task,
                completed=clamped_batch,
                total=batches,
                label=f"{clamped_batch}/{batches}",
            )

        console_width = self._live.console.width if self._live is not None else 80
        scalar_pairs: List[Tuple[str, str]] = []
        if presentation.show_step:
            scalar_pairs.append(("Step", str(presentation.step)))
        if presentation.loss is not None:
            scalar_pairs.append(
                ("Loss", presentation._format_value(presentation.loss, "loss"))
            )
        if presentation.learning_rate is not None:
            scalar_pairs.append(
                (
                    "Learning rate",
                    presentation._format_value(presentation.learning_rate, "lr"),
                )
            )
        if presentation.eta is not None:
            scalar_pairs.append(
                ("ETA", f"{presentation.eta:{presentation._precision('eta')}}s")
            )
        if presentation.show_samples:
            scalar_pairs.append(("Loss points", str(len(presentation.loss_history))))

        renderables = []
        if presentation.show_epoch_progress:
            renderables.append(self._epoch_progress)
        if presentation.show_batch_progress:
            renderables.append(self._batch_progress)

        if scalar_pairs:
            if console_width >= 56 and len(scalar_pairs) > 1:
                right_label_width = max(
                    len(scalar_pairs[idx][0])
                    for idx in range(1, len(scalar_pairs), 2)
                )
                grid = Table.grid(expand=True, padding=(0, _COLUMN_GAP))
                grid.add_column(style="bold cyan", width=_LABEL_WIDTH, no_wrap=True)
                grid.add_column(ratio=1, no_wrap=True)
                grid.add_column(style="bold cyan", width=right_label_width, no_wrap=True)
                grid.add_column(ratio=1, no_wrap=True)
                for idx in range(0, len(scalar_pairs), 2):
                    left_label, left_val = scalar_pairs[idx]
                    if idx + 1 < len(scalar_pairs):
                        right_label, right_val = scalar_pairs[idx + 1]
                    else:
                        right_label, right_val = "", ""
                    grid.add_row(left_label, left_val, right_label, right_val)
            else:
                grid = Table.grid(expand=True, padding=(0, _COLUMN_GAP))
                grid.add_column(style="bold cyan", width=_LABEL_WIDTH, no_wrap=True)
                grid.add_column()
                for label, val in scalar_pairs:
                    grid.add_row(label, val)
            renderables.append(grid)

        train_metrics = ", ".join(
            f"{name}={presentation._format_value(value, 'metric')}"
            for name, value in presentation.metrics.items()
        )
        val_metrics = ", ".join(
            f"{name}={presentation._format_value(value, 'metric')}"
            for name, value in presentation.validation.items()
        )
        if train_metrics or val_metrics:
            metric_grid = Table.grid(expand=True, padding=(0, _COLUMN_GAP))
            metric_grid.add_column(style="bold cyan", width=_LABEL_WIDTH, no_wrap=True)
            metric_grid.add_column()
            if train_metrics:
                metric_grid.add_row("Metrics", train_metrics)
            if val_metrics:
                metric_grid.add_row("Validation", val_metrics)
            renderables.append(metric_grid)

        if presentation.loss_history:
            progress_steps = (
                presentation.run_step
                if presentation.run_step is not None
                else presentation.step
            )
            total_steps = (
                presentation.total_steps
                if presentation.total_steps > 0
                else self._total_steps
            )
            renderables.append(
                _build_loss_trend_text(
                    presentation.loss_history,
                    total_steps=total_steps,
                    progress_steps=progress_steps,
                    console_width=console_width,
                    ascii_only=self._ascii_only,
                )
            )

        if presentation.health:
            health_text = Text("Health".ljust(_LABEL_WIDTH + _COLUMN_GAP), style="bold cyan")
            has_critical = any(
                str(issue.get("kind", "")).lower() in _CRITICAL_HEALTH_KINDS
                for issue in presentation.health
            )
            details = ", ".join(
                str(issue.get("kind", "issue")) for issue in presentation.health
            )
            health_text.append(
                details,
                style="bold red" if has_critical else "bold yellow",
            )
            renderables.append(health_text)

        return Panel(
            Group(*renderables),
            title="VanillaNets live training",
            border_style="blue",
        )

    def stop(self) -> None:
        if self._live is not None:
            try:
                self._live.stop()
            finally:
                self._live = None


class FallbackRenderer:
    """Write a compact terminal line when Rich is unavailable."""

    def __init__(self, stream=None):
        self.stream = stream
        self._last_len = 0
        self._total_steps = 0

    def start(self, ctx, _config) -> bool:
        self._last_len = 0
        self._total_steps = max(0, int(ctx.total_steps or 0))
        return True

    def render(self, presentation: MonitorPresentation) -> None:
        stream = self.stream if self.stream is not None else sys.stdout
        term_width = shutil.get_terminal_size((80, 20)).columns
        spark = ""
        if presentation.loss_history and term_width >= 72:
            progress_steps = (
                presentation.run_step
                if presentation.run_step is not None
                else presentation.step
            )
            total_steps = (
                presentation.total_steps
                if presentation.total_steps > 0
                else self._total_steps
            )
            spark = _sparkline(
                presentation.loss_history,
                total_steps=total_steps,
                progress_steps=progress_steps,
                width=16,
                ascii_only=True,
                empty=".",
            )
        line = presentation.line(sparkline=spark)
        is_tty = bool(getattr(stream, "isatty", lambda: False)())
        if is_tty:
            max_len = max(1, term_width - 1)
            if len(line) > max_len:
                line = line[: max(0, max_len - 3)] + "..."
            padding = " " * max(0, self._last_len - len(line))
            stream.write("\r" + line + padding)
            self._last_len = len(line)
        else:
            stream.write(line + "\n")
            self._last_len = 0
        stream.flush()

    def stop(self) -> None:
        stream = self.stream if self.stream is not None else sys.stdout
        if bool(getattr(stream, "isatty", lambda: False)()) and self._last_len:
            stream.write("\n")
            stream.flush()
        self._last_len = 0


def _sparkline(
    values,
    total_steps: int,
    progress_steps: int,
    width: int,
    *,
    ascii_only: bool = False,
    empty: str = " ",
) -> str:
    """Render an auto-log, NaN/Inf-safe sparkline across total_steps."""
    graph, _ = _sparkline_with_scale(
        values,
        total_steps=total_steps,
        progress_steps=progress_steps,
        width=width,
        ascii_only=ascii_only,
        empty=empty,
    )
    return graph


def _sparkline_with_scale(
    values,
    total_steps: int,
    progress_steps: int,
    width: int,
    *,
    ascii_only: bool = False,
    empty: str = " ",
) -> Tuple[str, bool]:
    """Return (sparkline_str, used_log_scale)."""
    if width <= 0:
        return "", False

    glyphs = "._-:=+*#" if ascii_only else "▁▂▃▄▅▆▇█"
    bad_glyph = "!"
    flat_glyph = glyphs[3]

    if total_steps <= 0 or progress_steps <= 0 or not values:
        return empty * width, False

    progress = min(progress_steps, total_steps)
    observed = [float(v) for v in values[-progress:]]
    if not observed:
        return empty * width, False

    filled = min(width, max(1, ceil(progress / total_steps * width)))

    finite_all = [v for v in observed if math.isfinite(v)]
    if not finite_all:
        return (bad_glyph * filled) + (empty * (width - filled)), False

    raw_lo = min(finite_all)
    raw_hi = max(finite_all)
    use_log = raw_lo > 0.0 and (raw_hi / raw_lo) >= 8.0

    m = len(observed)
    buckets: List[Optional[float]] = []

    if m == 1:
        v = observed[0]
        val = math.log(v) if (use_log and math.isfinite(v)) else v
        buckets = [val] * filled
    elif m >= filled:
        for i in range(filled):
            start = (i * m) // filled
            end = max(start + 1, ((i + 1) * m) // filled)
            chunk = observed[start:end]
            if any(not math.isfinite(v) for v in chunk):
                buckets.append(None)
            elif use_log:
                buckets.append(sum(math.log(v) for v in chunk) / len(chunk))
            else:
                buckets.append(sum(chunk) / len(chunk))
    else:
        for i in range(filled):
            pos = i * (m - 1) / (filled - 1)
            left = int(pos)
            right = min(left + 1, m - 1)
            fraction = pos - left
            nearest = observed[right] if fraction >= 0.5 else observed[left]
            if not math.isfinite(nearest):
                buckets.append(None)
            elif not math.isfinite(observed[left]):
                v = observed[right]
                buckets.append(math.log(v) if use_log else v)
            elif not math.isfinite(observed[right]):
                v = observed[left]
                buckets.append(math.log(v) if use_log else v)
            else:
                a = math.log(observed[left]) if use_log else observed[left]
                b = math.log(observed[right]) if use_log else observed[right]
                buckets.append(a * (1.0 - fraction) + b * fraction)

    finite_buckets = [b for b in buckets if b is not None and math.isfinite(b)]
    if not finite_buckets:
        return (bad_glyph * filled) + (empty * (width - filled)), use_log

    lo_b = min(finite_buckets)
    hi_b = max(finite_buckets)
    span_b = hi_b - lo_b

    chars: List[str] = []
    last_idx = len(glyphs) - 1
    for val in buckets:
        if val is None or not math.isfinite(val):
            chars.append(bad_glyph)
        elif span_b < 1e-12:
            chars.append(flat_glyph)
        else:
            idx = max(0, min(last_idx, round((val - lo_b) / span_b * last_idx)))
            chars.append(glyphs[idx])

    return "".join(chars) + (empty * (width - filled)), use_log


def _build_loss_trend_text(
    values,
    *,
    total_steps: int,
    progress_steps: int,
    console_width: int,
    ascii_only: bool = False,
):
    from rich.cells import cell_len
    from rich.text import Text

    label = "Loss trend".ljust(_LABEL_WIDTH + _COLUMN_GAP)
    track_char = "." if ascii_only else "·"
    inner_width = max(1, console_width - 4)  # Panel border (2) + default padding (2)

    take = min(progress_steps, max(1, total_steps))
    observed = [] if take <= 0 else [float(v) for v in values[-take:]]
    finite_vals = [v for v in observed if math.isfinite(v)]
    has_nonfinite = len(finite_vals) < len(observed)

    raw_lo = min(finite_vals) if finite_vals else None
    raw_hi = max(finite_vals) if finite_vals else None
    would_log = (
        raw_lo is not None
        and raw_hi is not None
        and raw_lo > 0.0
        and (raw_hi / raw_lo) >= 8.0
    )

    suffix_base = f"  min {raw_lo:.3g} max {raw_hi:.3g}" if finite_vals else ""
    if has_nonfinite:
        suffix_full = suffix_base + "  non-finite!"
    elif would_log:
        suffix_full = suffix_base + " (log)"
    else:
        suffix_full = suffix_base

    suffix = suffix_full
    graph_width = inner_width - cell_len(label) - cell_len(suffix)
    if graph_width < 12 and would_log and not has_nonfinite:
        suffix = suffix_base
        graph_width = inner_width - cell_len(label) - cell_len(suffix)
    if graph_width < 12 and suffix:
        suffix = "  non-finite!" if has_nonfinite else ""
        graph_width = inner_width - cell_len(label) - cell_len(suffix)
    if graph_width < 12:
        suffix = ""
        graph_width = max(0, inner_width - cell_len(label))
    if graph_width < 4 and would_log and not has_nonfinite:
        suffix = suffix_base

    trend = Text(label, style="bold cyan", no_wrap=True, overflow="crop")

    if graph_width >= 4:
        spark, _ = _sparkline_with_scale(
            observed,
            total_steps=total_steps,
            progress_steps=progress_steps,
            width=graph_width,
            ascii_only=ascii_only,
            empty=track_char,
        )
        curve_style = _trend_style(finite_vals, has_nonfinite)
        i = 0
        n = len(spark)
        while i < n:
            ch = spark[i]
            if ch == "!":
                j = i + 1
                while j < n and spark[j] == "!":
                    j += 1
                trend.append(spark[i:j], style="bold red")
                i = j
            elif ch == track_char:
                j = i + 1
                while j < n and spark[j] == track_char:
                    j += 1
                trend.append(spark[i:j], style="dim")
                i = j
            else:
                j = i + 1
                while j < n and spark[j] not in ("!", track_char):
                    j += 1
                trend.append(spark[i:j], style=curve_style)
                i = j

    if suffix:
        trend.append(suffix, style="bold red" if has_nonfinite else "dim")

    return trend


def _trend_style(finite_vals: List[float], has_nonfinite: bool) -> str:
    if has_nonfinite or len(finite_vals) < 2:
        return "bold yellow"
    lo = min(finite_vals)
    hi = max(finite_vals)
    span = hi - lo
    if span < 1e-12:
        return "bold yellow"
    window = max(1, len(finite_vals) // 4)
    start_avg = sum(finite_vals[:window]) / window
    end_avg = sum(finite_vals[-window:]) / window
    delta = end_avg - start_avg
    if delta < -0.01 * span:
        return "bold green"
    if delta > 0.01 * span:
        return "bold red"
    return "bold yellow"


def _ensure_utf8_stream(stream) -> None:
    """Make a writable stream capable of rendering Rich Unicode glyphs."""
    if sys.platform != "win32":
        return
    encoding = getattr(stream, "encoding", "")
    if encoding and encoding.lower().replace("-", "") == "utf8":
        return
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass