"""`uv run python -m publisher publish <id> [--release N] [--yes]` or `publish-all [--yes]`."""

import argparse
import subprocess
import sys
from pathlib import Path

from publisher import release
from publisher.download import fetch_https

ROOT = Path(__file__).resolve().parent.parent


def _git(arguments: list[str]) -> str:
    done = subprocess.run(  # noqa: S603
        ["git", "-C", str(ROOT), *arguments],  # noqa: S607
        check=True, capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    return done.stdout


def _ask(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def _approve(question: str) -> bool:
    """`--yes`: the question is still printed, so the log shows what was approved."""
    print(f"{question} yes (--yes)")
    return True


def main(argv: list[str]) -> int:
    """Run the command line; returns the exit status."""
    parser = argparse.ArgumentParser(prog="publisher")
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish", help="convert, check and publish one model")
    publish.add_argument("model_id")
    publish.add_argument(
        "--release", type=int, help="the n of <id>-v<n> (default: one after the latest)"
    )
    everything = commands.add_parser(
        "publish-all", help="publish every model that is not already released"
    )
    for command in (publish, everything):
        command.add_argument("--yes", action="store_true", help="upload without asking")
    arguments = parser.parse_args(argv)
    ask = _approve if arguments.yes else _ask
    tools = release.Tools(fetch_https, subprocess.run, ask, print, _git, sys.platform)
    try:
        if arguments.command == "publish-all":
            summary = release.publish_all(ROOT, tools)
            if summary.failed:
                return 1
            return 2 if summary.declined else 0
        outcome = release.publish(arguments.model_id, arguments.release, ROOT, tools)
    except release.STOPS as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 2 if outcome is release.Outcome.DECLINED else 0


if __name__ == "__main__":
    try:
        status = main(sys.argv[1:])
    except KeyboardInterrupt:
        print("\ninterrupted; an upload in progress leaves a draft release", file=sys.stderr)
        status = 130
    raise SystemExit(status)
