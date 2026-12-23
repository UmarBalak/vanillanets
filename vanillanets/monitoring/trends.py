"""Project metric histories onto terminal line charts."""

import math
from dataclasses import dataclass
from typing import FrozenSet, Tuple


@dataclass(frozen=True)
class TrendPlot:
    """A character grid and axis labels at the requested terminal size."""

    rows: Tuple[str, ...]
    values: Tuple[str, ...]
    steps: str
    scale: str
    validation_overlap: FrozenSet[Tuple[int, int]]


def _points(values):
    return [point for point in (
        item if isinstance(item, tuple) else (step, item)
        for step, item in enumerate(values, 1)
    ) if point[1] is not None]


def metric_plot(training, validation, total_steps, width, height, *, accuracy=False,
                ascii_only=False, show_range=False):
    """Connect batch readings and mark validation observations at their steps."""
    train, val = _points(training), _points(validation)
    observed = train + val
    first = 1 if total_steps else min((step for step, _ in observed), default=1)
    last = total_steps or max((step for step, _ in observed), default=1)
    observed = [(step, value) for step, value in observed if first <= step <= last]
    finite = [value for _, value in observed if math.isfinite(value)]
    lo, hi = min(finite, default=0.0), max(finite, default=0.0)
    percent = accuracy and 0 <= lo <= hi <= 1
    log_scale = not percent and lo > 0 and hi / lo >= 8
    scale = max(abs(lo), abs(hi)) or 1.0
    if percent:
        lo, hi, scale = 0.0, 1.0, 1.0

    def transform(value):
        return math.log(value) if log_scale else value / scale

    low, high = transform(lo), transform(hi)
    middle = height // 2
    x_scale, y_scale = (1, 1) if ascii_only else (2, 4)
    pixel_width = width * x_scale
    pixel_height = height * y_scale

    def column(step):
        return (step - first) * (pixel_width - 1) // max(1, last - first)

    def row(value):
        if high == low:
            return pixel_height // 2
        fraction = (high - transform(value)) / (high - low)
        return max(0, min(pixel_height - 1, round(fraction * (pixel_height - 1))))

    batches = {}
    for step, value in sorted(train, key=lambda point: point[0]):
        if first <= step <= last and math.isfinite(value):
            batches.setdefault(column(step), []).append(row(value))

    dots = ((1, 2, 4, 64), (8, 16, 32, 128))
    cells = [[0] * width for _ in range(height)]

    def plot(x, y):
        cells[y // y_scale][x // x_scale] |= dots[x % x_scale][y % y_scale]

    # Interpolate every subcell along the line between observed positions.
    previous = None
    for col, positions in batches.items():
        current = positions[-1]
        if previous is None:
            plot(col, current)
        else:
            left, old = previous
            distance = max(col - left, abs(current - old))
            for offset in range(1, distance + 1):
                x = left + round((col - left) * offset / distance)
                y = old + round((current - old) * offset / distance)
                plot(x, y)
        previous = col, current

    grid = [
        [("*" if ascii_only else chr(0x2800 | bits)) if bits else " " for bits in line]
        for line in cells
    ]
    if show_range:
        for col, positions in batches.items():
            top, bottom = min(positions) // y_scale, max(positions) // y_scale
            if top < bottom:
                for y in range(top, bottom + 1):
                    x = col // x_scale
                    if grid[y][x] == " ":
                        grid[y][x] = ":" if ascii_only else "┆"

    marker = "o" if ascii_only else "○"
    validation_overlap = set()
    for step, value in val:
        if first <= step <= last and math.isfinite(value):
            y, x = row(value) // y_scale, column(step) // x_scale
            if cells[y][x] and not ascii_only:
                # Keep the connected stroke when both readings share a cell.
                validation_overlap.add((y, x))
            else:
                grid[y][x] = marker
    for step, value in observed:
        if not math.isfinite(value):
            grid[0][column(step) // x_scale] = "!"

    labels = [""] * height
    if percent:
        labels[0], labels[middle], labels[-1] = "100%", "50%", "0%"
    elif finite and high == low:
        labels[middle] = f"{lo:.3g}"
    elif finite:
        midpoint = (low + high) / 2
        center = math.exp(midpoint) if log_scale else midpoint * scale
        labels[0], labels[middle], labels[-1] = (f"{value:.3g}" for value in (hi, center, lo))

    ticks = [" "] * width
    if first == last:
        labels_x = ((0, str(first)),)
    else:
        middle_step = str((first + last) // 2)
        labels_x = ((0, str(first)), (width // 2 - len(middle_step) // 2, middle_step),
                    (width - len(str(last)), str(last)))
    for start, text in labels_x:
        if 0 <= start and start + len(text) <= width:
            ticks[start:start + len(text)] = text

    return TrendPlot(tuple("".join(line) for line in grid), tuple(labels), "".join(ticks),
                     "log" if log_scale else "", frozenset(validation_overlap))
