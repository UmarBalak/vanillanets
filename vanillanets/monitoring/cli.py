"""CLI commands for monitoring configuration."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .config import ConfigurationError, MonitoringConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m vanillanets")
    commands = parser.add_subparsers(dest="command", required=True)
    monitor = commands.add_parser("monitor", help="Manage CLI monitoring")
    monitor_commands = monitor.add_subparsers(dest="monitor_command", required=True)

    init_parser = monitor_commands.add_parser(
        "init", help="Create per-user and project monitoring configs"
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing monitoring configs",
    )
    init_parser.add_argument(
        "--path",
        type=Path,
        help="Create at a custom path",
    )
    init_parser.add_argument(
        "--project-path",
        type=Path,
        help="Create the project config at a custom path",
    )

    show_parser = monitor_commands.add_parser(
        "show", help="Show the effective monitoring config"
    )
    show_parser.add_argument(
        "--source",
        choices=("auto", "user", "project", "none"),
        default="auto",
    )

    validate_parser = monitor_commands.add_parser(
        "validate", help="Validate effective monitoring config"
    )
    validate_parser.add_argument(
        "--source",
        choices=("auto", "user", "project", "none"),
        default="auto",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.command != "monitor":
        return 2

    try:
        if args.monitor_command == "init":
            user_path = MonitoringConfig.bootstrap(
                user_path=args.path,
                force=args.force,
            )
            project_path = MonitoringConfig.bootstrap_project(
                project_path=args.project_path,
                force=args.force,
            )
            print(f"User monitoring config: {user_path}")
            print(f"Project monitoring config: {project_path}")
            return 0

        if args.monitor_command == "show":
            config = MonitoringConfig.load(
                source=args.source,
                auto_init=False,
            )
            print(json.dumps(config.to_dict(), indent=2, sort_keys=True))
            return 0

        if args.monitor_command == "validate":
            MonitoringConfig.load(
                source=args.source,
                auto_init=False,
            )
            print("Monitoring configuration is valid")
            return 0
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2

    return 2
