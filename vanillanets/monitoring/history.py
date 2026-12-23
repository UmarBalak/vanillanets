"""Bounded metric histories that retain extrema and original step positions."""

import math


class MetricSeries:
    """Keep the first, last, min, max and first non-finite point per bucket."""

    def __init__(self, max_buckets, *, smoothing_window=1):
        self._capacity = max(2, max_buckets)
        self._alpha = 2 / (smoothing_window + 1)
        self.reset()

    def reset(self):
        self._buckets = {}
        self._span = 1
        self._last_step = 0
        self._average = None
        self._active_key = None
        self._low = self._high = self._bad = self._last = None

    @staticmethod
    def _combine(left, right):
        if not left:
            return right
        points = left + right
        if len(points) == 2 and left[-1][0] < right[0][0]:
            return points
        # Points arrive in step order. Find all representatives in one pass.
        low = high = bad = None
        for point in points:
            value = point[1]
            if not math.isfinite(value):
                if bad is None:
                    bad = point
                continue
            if low is None or value < low[1]:
                low = point
            if high is None or value > high[1]:
                high = point
        kept = {points[0][0]: points[0], points[-1][0]: points[-1]}
        for point in (low, high, bad):
            if point is not None:
                kept[point[0]] = point
        return tuple(sorted(kept.values()))

    def append(self, value, *, step=None):
        step = self._last_step + 1 if step is None else step
        self._last_step = step
        key = (step - 1) // self._span
        value = float(value)
        if self._alpha < 1 and math.isfinite(value):
            if self._average is not None:
                value = self._alpha * value + (1 - self._alpha) * self._average
            self._average = value
        point = (step, value)
        # During a long run most points land in the same bucket. Maintain
        # its representatives incrementally instead of sorting every batch.
        if key == self._active_key and step > self._last[0]:
            self._observe(point)
            return
        self._flush()
        bucket = self._buckets.get(key)
        if bucket:
            self._buckets[key] = self._combine(bucket, (point,))
        elif self._span == 1:
            self._buckets[key] = (point,)
        else:
            self._active_key = key
            self._low = self._high = self._bad = None
            self._observe(point)
            self._buckets[key] = (point,)
        if len(self._buckets) > self._capacity:
            self._flush()
            self._span *= 2
            compacted = {}
            for bucket, points in self._buckets.items():
                parent = bucket // 2
                compacted[parent] = self._combine(compacted.get(parent, ()), points)
            self._buckets = compacted

    def _flush(self, *, close=True):
        if self._active_key is None:
            return
        first = self._buckets[self._active_key][0]
        points = (first, self._low, self._high, self._bad, self._last)
        kept = {p[0]: p for p in points if p is not None}
        self._buckets[self._active_key] = tuple(sorted(kept.values()))
        if close:
            self._active_key = None

    def _observe(self, point):
        self._last = point
        value = point[1]
        if not math.isfinite(value):
            if self._bad is None:
                self._bad = point
        else:
            if self._low is None or value < self._low[1]:
                self._low = point
            if self._high is None or value > self._high[1]:
                self._high = point

    def values(self):
        self._flush(close=False)
        return tuple(point for bucket in self._buckets.values() for point in bucket)
