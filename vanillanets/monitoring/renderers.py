"""Rich and plain-text renderers for the same monitor presentation."""

import shutil
import sys
from enum import Enum

from .presenters import MonitorPresentation, RunSummary, loss_chart
from .trends import metric_plot
from .dashboard import architecture
from .keys import TerminalKeys


class InspectionAction(Enum):
    NEXT = "next"
    CONTINUE = "continue"
    SKIP_REMAINING = "skip_remaining"


def _interactive(stream):
    return getattr(stream, "isatty", lambda: False)() and sys.stdin is not None and sys.stdin.isatty()


def _read_action():
    if sys.stdin.readline().strip().lower() == "s":
        return InspectionAction.SKIP_REMAINING
    return InspectionAction.CONTINUE


def _inspection_sections(report, *, details=True):
    """Display labels and rows shared by the terminal renderers."""
    yield "title", f"Training step {report.step}"
    sample = report.prediction
    if sample:
        yield "heading", (f"1  Predict   First example: predicted {sample.predicted}, target {sample.target}"
                          f"  |  P(target) {sample.target_probability:.2%}")
        yield "row", f"2  Loss      Sample cross-entropy {sample.sample_loss:.5g}  |  batch loss {report.loss:.5g}"
    else:
        target = "" if report.target_value is None else f"  target {report.target_value:.6g}"
        yield "heading", f"1  Predict   First example, first output {report.output_value:.6g}{target}"
        error = "" if report.squared_error is None else f"Sample squared error {report.squared_error:.5g}  |  "
        yield "row", f"2  Loss      {error}Batch loss {report.loss:.6g}"
    w = report.weight
    if w is None:
        yield "row", "No finite matrix-weight gradient available"
        return
    scope = f"target column {w.target_column}" if w.target_column is not None else "weight matrix"
    yield "row", f"3  Gradient  Layer {w.layer} weights[{w.coord[0]}, {w.coord[1]}]  batch gradient {w.gradient:+.7g}"
    if details:
        yield "row", f"             Largest absolute gradient in {scope}"
        if report.gradient_terms:
            yield "row", report.gradient_trace()
    yield "heading", f"4  Update    {report.optimizer}"
    if not details:
        yield "row", f"   Weight {w.before:.6g} to {w.after:.6g}  (change {w.delta:+.5g})"
        return
    yield from _weight_arithmetic(w)


def _weight_arithmetic(w):
    if w.moments:
        m, v, eps = w.moments
        yield "row", f"   Corrected moments  mean gradient {m:.6g}  mean squared gradient {v:.6g}"
        yield "row", f"   {w.before:.6g} - {w.lr:.5g} * ({m:.6g}) / (sqrt({v:.6g}) + {eps:.4g}) ~= {w.after:.6g}"
    elif w.lr is not None:
        velocity = "" if w.momentum is None else f" + {w.momentum[0]:.5g} * ({w.momentum[1]:.6g})"
        yield "row", f"   {w.before:.6g}{velocity} - {w.lr:.5g} * ({w.gradient:.6g}) ~= {w.after:.6g}"
    yield "row", f"Before {w.before:.9g}  change {w.delta:+.9g}  after {w.after:.9g}"


class RichTerminalRenderer:
    """Update a compact Rich display on interactive streams."""

    compact = False

    def __init__(self, stream=None):
        self.stream = stream
        self._live = None
        self._console = None
        self._ascii_only = False
        self._total_steps = 0
        self._keys = TerminalKeys()
        self.network = ""

    def start(self, ctx, config) -> bool:
        stream = self.stream if self.stream is not None else sys.stdout
        if not getattr(stream, "isatty", lambda: False)():
            return False
        try:
            from rich.console import Console
            from rich.live import Live
        except ImportError:
            return False

        _ensure_utf8_stream(stream)
        self._console = Console(file=stream)
        encoding = (self._console.encoding or "").lower().replace("-", "")
        self._ascii_only = encoding not in ("utf8", "utf16", "utf32")
        self._total_steps = max(0, int(ctx.total_steps))
        self._live = Live(
            "VanillaNets  Initializing",
            auto_refresh=False,
            transient=True,
            console=self._console,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._live.start(refresh=True)
        if hasattr(ctx, "model"):
            self.network = architecture(ctx.model) + "   /   " + type(ctx.model.optimizer).__name__
            if self._ascii_only:
                self.network = self.network.replace("→", "->")
        if self.stream is None:
            self._keys.start()
        return True

    @property
    def controls_active(self):
        return self._keys.fd is not None

    @property
    def line_input(self):
        return _interactive(self._console.file)

    def poll_view(self):
        key = self._keys.read()
        return key if key in (" ", "n", "f", "b", "w", "g", "d", "?") else ""

    def navigate(self, report, current, view):
        from rich.console import Group
        from rich.live import Live
        from rich.text import Text

        self._live.stop()
        try:
            with self._console.screen(), Live(console=self._console, auto_refresh=False,
                                               transient=True, redirect_stdout=False,
                                               redirect_stderr=False) as page:
                while True:
                    body = [Text(f"Training step {report.step}   /   Paused", style="bold cyan"),
                            Text("Space Resume   N Next   F Forward   B Backward   W Weights"),
                            Text("G Graphs   D Diagnostics   ? Explain   S Skip pauses   Esc Dashboard"), Text("")]
                    if view == "?":
                        body.extend(Text(line) for line in (
                            "F  Prediction uses the first example. Batch loss covers all examples.",
                            "B  Input gradient RMS measures the typical signal passed back through a layer.",
                            "W  A weight gradient measures how the loss responds to that weight.",
                            "   The optimizer uses this gradient and any stored state to choose the change.",
                            "G  Compare training with validation on separate examples.",
                            "D  Check whether findings repeat before changing the model.",
                        ))
                        if current.activation_note:
                            body.append(Text(current.activation_note))
                    elif view == "g" and current.loss_history:
                        charts, _ = self._trend_charts(current, max(26, self._console.width),
                                                       max(3, (self._console.height - 13) // 2), stack=True)
                        body.append(charts)
                    elif view == "g":
                        body.append(Text("Enable loss history to plot training metrics."))
                    elif view == "d":
                        body.extend(Text(issue["label"]) for issue in current.health)
                        if not current.health:
                            body.append(Text("No recent findings"))
                        body.extend(Text(line) for line in current.observation_details)
                    elif view == "b":
                        body.append(Text("Backward   /   Input gradient RMS", style="bold"))
                        body.append(Text("RMS measures the typical size of the gradient passed to the previous layer."))
                        peak = max((layer.gradient_rms or 0 for layer in report.layers), default=0)
                        for layer in reversed(report.layers):
                            value = layer.gradient_rms
                            if value is not None:
                                ratio = value / peak if peak else 0
                                bar = "#" * round(22 * ratio) if 0 <= ratio <= 1 else ""
                                body.append(Text(f"{layer.index} {layer.name:<16} {value:10.4g}  {bar}"))
                        if report.gradient_terms:
                            body.append(Text(report.gradient_trace()))
                    elif view == "f":
                        body.append(Text(self.network, style="bold"))
                        for layer in report.layers:
                            body.append(Text(f"{layer.index} {layer.name:<18} {layer.shape}"))
                        if report.prediction:
                            body.append(Text("First example   /   Highest probabilities", style="bold"))
                            for label, probability in report.prediction.ranked:
                                mark = "  target" if label == report.prediction.target else ""
                                bar = "#" * round(30 * probability) if 0 <= probability <= 1 else ""
                                body.append(Text(f"{label:4}  {probability:7.2%}  {bar}{mark}"))
                        else:
                            body.append(Text(f"First output {report.output_value:.6g}"))
                    else:
                        for role, line in _inspection_sections(report):
                            if role != "title":
                                body.append(Text(line, style="bold cyan" if role == "heading" else ""))
                    page.update(Group(*body), refresh=True)
                    key = self._keys.read(wait=True)
                    if key in (" ", "\r", "\n", "\x1b"):
                        return InspectionAction.CONTINUE
                    if key == "s":
                        return InspectionAction.SKIP_REMAINING
                    if key == "n":
                        return InspectionAction.NEXT
                    view = key
        finally:
            self._live.start(refresh=True)

    def render(self, presentation: MonitorPresentation) -> None:
        if self._live is not None:
            self._live.update(self.render_panel(presentation), refresh=True)

    def show_inspection(self, report, *, pause=True):
        from rich.console import Group
        from rich.panel import Panel
        from rich.text import Text

        sections = _inspection_sections(report, details=pause)
        _, title = next(sections)
        body = []
        for role, line in sections:
            if role == "section":
                body.append(Text(""))
            body.append(Text(line, style="bold cyan" if role != "row" else ""))
        interactive = pause and _interactive(self._console.file)
        if interactive:
            body.extend([Text(""), Text("Enter  Resume     S + Enter  Skip remaining pauses", style="bold cyan")])
        panel = Panel(Group(*body), title=title, title_align="left", border_style="cyan", padding=(1, 2))
        if not interactive:
            self._console.print(panel)
            return InspectionAction.CONTINUE
        self._live.stop()
        try:
            with self._console.screen():
                self._console.print(panel)
                return _read_action()
        finally:
            self._live.start(refresh=True)

    def render_panel(self, presentation):
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        width, height = self._console.size if self._console is not None else (80, 24)
        display_epoch = presentation.run_epoch if presentation.run_epoch is not None else presentation.epoch
        if self.compact:
            progress = presentation.progress()
            percent = f"  {progress:.1%}" if progress is not None else ""
            return Text(f"VanillaNets  /  VS Code    Epoch {display_epoch}    Step {presentation.run_step}{percent}",
                        style="bold cyan")
        header = [Text("VanillaNets  Training", style="bold")]
        if self.network and height >= 18:
            header.append(Text(self.network, overflow="ellipsis", no_wrap=True))
        if self.controls_active:
            header.append(Text("Space Inspect   W Weight calculation   ? Explain" if presentation.focused else
                               "Space Pause  N Next  F Forward  B Backward  W Weights  G Graphs  D Health  ? Help",
                               style="cyan"))
        progress = []
        if presentation.show_epoch_progress:
            epochs = presentation.total_epochs or "?"
            progress.append(f"Epoch {display_epoch}/{epochs}")
        if presentation.show_batch_progress:
            progress.append(f"Batch {presentation.batch}/{presentation.batches}")
        if presentation.show_step:
            progress.append(presentation.step_label().capitalize())
        fraction = presentation.progress()
        if fraction is not None and progress:
            progress.append(f"{fraction:.1%}")
        if presentation.elapsed is not None:
            progress.append(f"Elapsed {presentation.elapsed:.1f}s")
        if presentation.eta is not None:
            eta = "<1s" if 0 < presentation.eta < 1 else f"{presentation.eta:.0f}s"
            progress.append(f"ETA {eta}")
        if progress:
            header.append(Text("  ".join(progress), overflow="fold"))
        if fraction is not None and progress and height >= 9:
            bar_width = min(56, width)
            completed = round(fraction * bar_width)
            bar = Text(("#" if self._ascii_only else "━") * completed, style="cyan")
            bar.append(("-" if self._ascii_only else "─") * (bar_width - completed), style="dim")
            header.append(bar)

        used_rows = len(header)
        if presentation.detail_level == "minimal":
            if presentation.loss is not None:
                header.append(Text(f"Loss {presentation._format_value(presentation.loss, 'loss')}"))
                used_rows += 1
        else:
            metric_rows = presentation.metric_rows()
            if metric_rows:
                header.append(_metric_table(metric_rows, width))
                used_rows += len(metric_rows) + 2
        if presentation.loss_history and width >= 26 and height >= 14:
            if height >= 23:
                header.append(Text(""))
                used_rows += 1
            chart_height = 7 if height >= 29 else 5 if height >= 19 else 3
            charts, chart_rows = self._trend_charts(presentation, width, chart_height,
                                                   stack=height >= 32, focused=presentation.focused)
            header.append(charts)
            used_rows += chart_rows
        elif presentation.loss_history and width >= 22 and height >= 8:
            spark, _ = loss_chart(presentation.loss_history, presentation.total_steps,
                                  width - 12, ascii_only=True)
            header.append(Text("Loss trend  " + spark, style="cyan"))
            used_rows += 1

        if presentation.focused and presentation.activation_note and height - used_rows >= 3:
            header.append(Text(presentation.activation_note, style="cyan"))
            header.append(Text("ReLU returns zero for nonpositive inputs. One batch cannot show persistent inactivity."))
        if not presentation.focused and presentation.layer_rows and height - used_rows >= 6 and width >= 28:
            rows = presentation.layer_rows
            limit = len(rows) if presentation.full_layer_table else min(6, height - used_rows - 3)
            if len(rows) > limit:
                limit -= 1
            first = (limit + 1) // 2
            last = limit // 2
            indices = (*range(first), *range(len(rows) - last, len(rows))) if limit < len(rows) else range(len(rows))
            header.append(Text(f"Layer diagnostics  Sampled step {presentation.layer_step}", style="bold"))
            table = Table(box=None, padding=(0, 1), pad_edge=False)
            if width < 45:
                columns = (0, 3)
            elif width < 105 and len(presentation.layer_columns) > 6:
                columns = (0, 1, 2, 3, 6)
            else:
                columns = tuple(range(len(presentation.layer_columns)))
            for col in columns:
                table.add_column(presentation.layer_columns[col], overflow="ellipsis", no_wrap=True)
            for index in indices:
                if index == len(rows) - last and limit < len(rows):
                    table.add_row(f"... {len(rows) - limit} more", *("" for _ in columns[1:]))
                table.add_row(*(rows[index][col] for col in columns))
            header.append(table)
            used_rows += min(len(rows), limit) + (3 if limit < len(rows) else 2)
            if (presentation.gradient_flow and presentation.detail_level == "debug"
                    and height - used_rows >= len(indices) + 4):
                header.append(Text("Gradient flow  Layer-input RMS (log)", style="bold"))
                for index in indices:
                    header.append(Text(presentation.gradient_flow[index]))
                used_rows += len(indices) + 1
        if presentation.health:
            issue = presentation.health[0]
            style = {"critical": "red", "warning": "yellow"}.get(issue["severity"], "dim")
            remaining = len(presentation.health) - 1
            suffix = f"  (+{remaining} more)" if remaining else ""
            header.append(Text(f"Health  {issue['label']}{suffix}", style=style,
                               overflow="fold"))
        elif presentation.show_health and height >= 10:
            header.append(Text("Health  No recent findings", style="dim"))
        if presentation.detail_level == "debug" and height - used_rows >= 5 and width >= 60:
            header.extend(Text(line, style="dim", overflow="fold")
                          for line in presentation.observation_details)
        return Group(*header)

    def _trend_charts(self, presentation, width, height, *, stack=False, focused=False):
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        charts = [("loss", presentation.loss_history)]
        if not focused:
            charts.extend(presentation.extra_trends)
        side_by_side = len(charts) == 2 and (width - 3) // 2 - 9 >= (48 if stack else 32)
        if len(charts) == 2 and not side_by_side and not stack:
            height = min(height, 3)
        validation = dict(presentation.validation_trends)
        chart_width = (width - 3) // 2 if side_by_side else width
        show_range = presentation.detail_level == "debug"
        plots = [
            self._trend(name, train, validation.get(name, ()), presentation.total_steps,
                        chart_width, height, show_range=show_range)
            for name, train in charts
        ]
        for (name, train), plot in zip(charts, plots):
            if name == "accuracy" and train:
                latest = train[-1][1] if isinstance(train[-1], tuple) else train[-1]
                label = "EMA" if presentation.smoothed else "Batch"
                plot.append(f"\n{label} {latest:.2%}", style="bright_cyan")
                if validation.get(name):
                    reading = validation[name][-1]
                    value = reading[1] if isinstance(reading, tuple) else reading
                    plot.append(f"   Val {value:.2%}", style="magenta")
        legend = Text("Training step  ")
        if presentation.smoothed:
            batch = "Smoothed training (20 batches)" if width >= 62 else "Training EMA (20 batches)"
        else:
            batch = "Training"
        legend.append(("- " if self._ascii_only else "━ ") + batch, style="bright_cyan")
        if any(validation.get(name) for name, _ in charts):
            legend.append("  ")
            legend.append("o Validation (per epoch)" if self._ascii_only else "○ Validation (per epoch)",
                          style="magenta")
        if side_by_side:
            grid = Table.grid(padding=(0, 3), pad_edge=False)
            grid.add_column(width=chart_width)
            grid.add_column(width=chart_width)
            grid.add_row(*plots)
            return Group(grid, legend), height + 4 + int(any(name == "accuracy" for name, _ in charts))
        return Group(*plots, legend), len(plots) * (height + 3) + 1 + int(any(name == "accuracy" for name, _ in charts))

    def _trend(self, name, train, validation, total_steps, width, height, *, show_range):
        from rich.text import Text

        axis_width = 8
        plot_width = width - axis_width - 1
        plot = metric_plot(train, validation, total_steps, plot_width, height,
                           accuracy=name == "accuracy", ascii_only=self._ascii_only,
                           show_range=show_range)
        vertical, corner, horizontal = "|+-" if self._ascii_only else "│└─"
        label = "Loss trend" if name == "loss" else name.replace("_", " ").capitalize()
        title = f"{label} (log)" if plot.scale else label
        text = Text(title, style="bold", no_wrap=True, overflow="crop")
        for row, (value, line) in enumerate(zip(plot.values, plot.rows)):
            text.append(f"\n{value:>{axis_width}}{vertical}")
            start = 0
            for index, char in enumerate(line):
                if char in ("o", "○", "!", "┆", ":") or (row, index) in plot.validation_overlap:
                    text.append(line[start:index], style="bright_cyan")
                    style = "red" if char == "!" else "dim cyan" if char in ("┆", ":") else "magenta"
                    text.append(char, style=style)
                    start = index + 1
            text.append(line[start:], style="bright_cyan")
        text.append("\n" + " " * axis_width + corner + horizontal * plot_width, style="dim")
        text.append("\n" + " " * (axis_width + 1) + plot.steps.rstrip())
        return text

    def stop(self) -> None:
        self._keys.stop()
        if self._live is not None:
            live, self._live = self._live, None
            live.stop()

    def finish(self, lines, *, presentation=None) -> None:
        from rich.text import Text

        if self._console is not None:
            if self.compact and isinstance(lines, RunSummary):
                self._console.print(Text("\n".join(lines.lines(compact=True)), style="bold cyan"))
                return
            if isinstance(lines, RunSummary):
                self._console.print(Text(lines.title, style="bold bright_cyan"))
                self._console.print(Text(lines.duration, style="dim"))
                self._console.print(Text(lines.timing))
                if lines.readings:
                    self._console.print(_metric_table(lines.readings, self._console.width, title="Results"))
                for note in lines.notes:
                    self._console.print(Text(note, style="dim"))
                if presentation and presentation.focused and presentation.activation_note:
                    self._console.print(Text(presentation.activation_note))
            if presentation is not None and presentation.loss_history and self._console.width >= 26:
                charts, _ = self._trend_charts(presentation, self._console.width, 7, stack=True)
                if isinstance(lines, RunSummary):
                    self._console.print()
                self._console.print(charts)
            if not isinstance(lines, RunSummary):
                self._console.print(Text("\n".join(lines)))


class FallbackRenderer:
    """Write concise plain-text progress and a persistent summary."""

    compact = False

    @property
    def line_input(self):
        return _interactive(self.stream)

    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stdout
        self._last_len = 0

    def start(self, ctx, config) -> bool:
        self._last_len = 0
        return True

    def show_inspection(self, report, *, pause=True):
        self.stop()
        print("\n".join(line for _, line in _inspection_sections(report)), file=self.stream, flush=True)
        if pause and _interactive(self.stream):
            print("Enter to continue, S to skip remaining inspections", file=self.stream, flush=True)
            return _read_action()
        return InspectionAction.CONTINUE

    def render(self, presentation: MonitorPresentation) -> None:
        width = shutil.get_terminal_size((80, 20)).columns
        spark = ""
        if presentation.loss_history and width >= 72:
            spark, _ = loss_chart(presentation.loss_history, presentation.total_steps, 16,
                                  ascii_only=True, empty=" ")
        line = presentation.line(sparkline=spark)
        if self.compact:
            line = f"VanillaNets / VS Code   Step {presentation.run_step}/{presentation.total_steps}"
        if getattr(self.stream, "isatty", lambda: False)():
            max_len = max(1, width - 1)
            if len(line) > max_len:
                line = line[:max_len - min(max_len, 3)] + "." * min(max_len, 3)
            self.stream.write("\r" + line.ljust(self._last_len))
            self._last_len = len(line)
        else:
            self.stream.write(line + "\n")
        self.stream.flush()

    def stop(self) -> None:
        if self._last_len:
            self.stream.write("\n")
            self.stream.flush()
            self._last_len = 0

    def finish(self, lines, *, presentation=None) -> None:
        output = lines.lines(compact=self.compact) if isinstance(lines, RunSummary) else lines
        self.stream.write("\n".join(output) + "\n")
        if presentation and presentation.focused and presentation.activation_note and not self.compact:
            self.stream.write(presentation.activation_note + "\n")
        self.stream.flush()


def _metric_table(rows, width, *, title="Metrics"):
    from rich import box
    from rich.table import Table
    from rich.text import Text

    columns = tuple(dict.fromkeys(name for _, row in rows for name in row))
    table = Table(box=box.SIMPLE, show_edge=False, pad_edge=False, padding=(0, 1),
                  collapse_padding=True, header_style="bold")
    table.add_column(title, overflow="ellipsis", no_wrap=True)
    for name in columns:
        label = "LR" if name == "Learning rate" and width < 60 else name
        table.add_column(label, justify="right", overflow="ellipsis", no_wrap=True)
    for label, values in rows:
        label_style = "bold" if not label.startswith("Best") else "dim"
        table.add_row(Text(label, style=label_style), *(values.get(name, "") for name in columns))
    return table


def _ensure_utf8_stream(stream) -> None:
    """Make a writable stream capable of rendering Rich Unicode glyphs."""
    if sys.platform == "win32":
        encoding = getattr(stream, "encoding", None)
        if not encoding or encoding.lower().replace("-", "") != "utf8":
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass


def print_classification_report(history, predictions, targets, *, num_classes=None):
    """Print the first 12 batch metrics and a class confusion matrix."""
    from vanillanets.metrics import ConfusionMatrix

    matrix = ConfusionMatrix().calculate(predictions, targets, num_classes=num_classes)
    rows = []
    accuracy = history.step_metrics.get("accuracy")
    for index, step in enumerate(history.steps[:12]):
        score = f"{accuracy[index]:.2%}" if accuracy is not None else "-"
        rows.append((f"Step {step}", f"{history.step_loss[index]:.4f}", score))
    try:
        from rich import box
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text
    except ImportError:
        if rows:
            print("\nFirst 12 training batches")
            print(f"{'Step':>10}  {'Loss':>8}  {'Accuracy':>9}")
            for step, loss, score in rows:
                print(f"{step:>10}  {loss:>8}  {score:>9}")
        print("\nConfusion matrix (rows are actual classes, columns are predictions)")
        print(matrix)
        return

    console = Console()
    console.print()
    sample = Table(box=box.SIMPLE, show_edge=False, pad_edge=False, header_style="bold")
    sample.add_column("First 12 batches", justify="left")
    sample.add_column("Loss", justify="right")
    sample.add_column("Accuracy", justify="right")
    for row in rows:
        sample.add_row(*row)
    if rows:
        console.print(sample)

    table = Table(box=box.SIMPLE, show_edge=False, pad_edge=False, header_style="bold",
                  title="Confusion matrix", title_justify="left",
                  caption="Rows are actual classes. Columns are predictions.",
                  caption_justify="left")
    table.add_column("Actual", style="bold", justify="left")
    for digit in range(len(matrix)):
        table.add_column(str(digit), justify="right")
    for actual, counts in enumerate(matrix):
        cells = []
        for predicted, count in enumerate(counts):
            if actual == predicted:
                cells.append(Text(str(count), style="bold green"))
            elif count:
                cells.append(Text(str(count), style="bold yellow"))
            else:
                cells.append(Text(".", style="dim"))
        table.add_row(str(actual), *cells)
    console.print()
    console.print(table)
