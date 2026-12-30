"""Shared command-line options for the three dataset examples."""

import argparse
import math

from vanillanets import LiveMonitor
from vanillanets.monitoring.config import PROFILE_OVERRIDES


def training_options(description, *, epochs, default, details=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--monitor", choices=["off", "auto", *PROFILE_OVERRIDES],
                        default=default, help="auto loads your configuration (default: %(default)s).")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--delay", type=float, default=0, help="Optional seconds per update.")
    parser.add_argument("--inspect-step", type=int, action="append", default=[], metavar="N",
                        help="Inspect optimizer update N (one-based, repeatable).")
    if details:
        parser.add_argument("--details", action="store_true",
                            help="Print the first 12 batch readings and the test confusion matrix.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if any(step < 1 for step in args.inspect_step):
        parser.error("--inspect-step must be positive")
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")
    if args.monitor == "off" and (args.inspect_step or args.delay):
        parser.error("--inspect-step and --delay need monitoring enabled")
    return args


def example_monitor(args, **options):
    if args.monitor == "off":
        return False
    if args.monitor != "auto":
        # Compare built-in profiles without project or environment overrides.
        options.update(profile=args.monitor, source="none", env=False)
    return LiveMonitor.from_config(inspect_steps=args.inspect_step, delay=args.delay, **options)
