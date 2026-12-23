"""Measure monitoring costs with deterministic NumPy training."""

import argparse
import platform
import statistics
import time
import tracemalloc

import numpy as np

from vanillanets import Adam, DenseLayer, LiveMonitor, Model, ReLU
from vanillanets.losses import MeanSquaredError


class Sink:
    """Discard plain-text output while exercising its formatting and refresh."""

    def write(self, _text):
        pass

    def flush(self):
        pass


def run(args, profile, *, trace_memory=False):
    rng = np.random.default_rng(61)
    X = rng.standard_normal((args.samples, args.width))
    y = X[:, :1]
    model = Model(seed=42)
    model.add(DenseLayer(args.width, args.width, seed=17))
    model.add(ReLU())
    model.add(DenseLayer(args.width, 1, seed=23))
    model.set(loss=MeanSquaredError(), optimizer=Adam())
    monitor = LiveMonitor(profile=profile, source="none", env=False, stream=Sink()) if profile else None
    callbacks = [] if monitor is None else [monitor]

    if trace_memory:
        tracemalloc.start()
    start = time.perf_counter()
    try:
        model.fit(X, y, epochs=args.epochs, batch_size=32, shuffle=True,
                  print_every=0, callbacks=callbacks)
        elapsed = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] if trace_memory else None
    finally:
        if trace_memory:
            tracemalloc.stop()
    snapshots = 0 if monitor is None else len(monitor.snapshots)
    points = 0 if monitor is None else sum(map(len, monitor.metric_history.values()))
    return elapsed, peak, snapshots, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    print(f"{platform.platform()} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"samples={args.samples} width={args.width} epochs={args.epochs} batch=32")
    print(f"{'Profile':<12} {'Median (s)':>10} {'vs off':>10} {'Peak (MiB)':>12} {'Snapshots':>10} {'Points':>8}")
    profiles = (None, "basic", "learning", "debug", "balanced", "minimal", "detailed")
    trials = {profile: [] for profile in profiles}
    for profile in profiles:
        run(args, profile)
    for repeat in range(args.repeats):
        offset = repeat % len(profiles)
        for profile in profiles[offset:] + profiles[:offset]:
            trials[profile].append(run(args, profile)[0])

    baseline = statistics.median(trials[None])
    for profile in profiles:
        elapsed = statistics.median(trials[profile])
        _, peak, snapshots, points = run(args, profile, trace_memory=True)
        print(f"{profile or 'off':<12} {elapsed:10.3f} {elapsed / baseline:9.2f}x"
              f" {peak / 2 ** 20:12.2f} {snapshots:10} {points:8}")


if __name__ == "__main__":
    main()
