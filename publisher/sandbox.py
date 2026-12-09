"""Run a recipe's convert.py with no network, an empty environment and a fresh environment.

The conversion loads untrusted input (SpeciesNet's weights are a pickle, which runs code).
On macOS it runs under `sandbox-exec`: network denied, writes allowed only in the output
directory, file contents under the owner's home unreadable except the few directories the
conversion needs. There is no fallback: on another system the step refuses to run.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from publisher.recipe import Recipe

ENVIRONMENT = {"PATH": "/usr/bin:/bin"}
CONVERT_TIMEOUT_SECONDS = 3600

Run = Callable[..., subprocess.CompletedProcess]


class SandboxError(Exception):
    """The sandbox, the environment or the conversion failed."""


def _literal(path: Path) -> str:
    text = str(path.resolve())
    if '"' in text or "\\" in text:
        raise SandboxError("a path with a quote or a backslash cannot go in the sandbox profile")
    return f'"{text}"'


def profile(out_dir: Path, readable: list[Path], hidden_home: Path | None) -> str:
    """The sandbox profile (SBPL; the last matching rule wins)."""
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        f'(allow file-write* (subpath {_literal(out_dir)}) (literal "/dev/null"))',
    ]
    if hidden_home is not None:
        lines.append(f"(deny file-read-data (subpath {_literal(hidden_home)}))")
        lines += [f"(allow file-read-data (subpath {_literal(path)}))" for path in readable]
    return "\n".join(lines) + "\n"


def sync_command(recipe: Recipe, venv: Path) -> list[str]:
    """Create the recipe's environment from its lock file only: hashes checked, no builds."""
    return [
        "uv", "--no-config", "sync", "--frozen", "--no-build", "--no-install-project",
        "--project", str(recipe.directory), "--python-preference", "managed",
    ]  # fmt: skip


def convert_command(
    recipe: Recipe, venv: Path, source_dir: Path, out_dir: Path, hidden_home: Path | None
) -> list[str]:
    """The sandboxed argument vector: the venv's python, isolated, with only two paths."""
    readable = [venv, source_dir, recipe.directory, _python_home(venv), out_dir]
    return [
        "/usr/bin/sandbox-exec", "-p", profile(out_dir, readable, hidden_home),
        str(venv / "bin" / "python"), "-I", str(recipe.directory / "convert.py"),
        str(source_dir), str(out_dir),
    ]  # fmt: skip


def _python_home(venv: Path) -> Path:
    """The interpreter's installation, from the venv's pyvenv.cfg (read-only for the run)."""
    config = venv / "pyvenv.cfg"
    if not config.is_file():
        return venv
    for line in config.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home":
            return Path(value.strip()).resolve().parent
    return venv


def run_conversion(
    recipe: Recipe,
    source_dir: Path,
    out_dir: Path,
    work_dir: Path,
    run: Run = subprocess.run,
    platform: str = sys.platform,
) -> None:
    """Build a fresh environment, then run convert.py in the sandbox.

    The environment is created from scratch every time (an old one is deleted first). The
    environment step needs the network (PyPI, wheels only, hashes from the lock file); the
    conversion itself never has it.

    Raises SandboxError on a system without `sandbox-exec` and on any failure.
    """
    if platform != "darwin":
        raise SandboxError("the conversion needs macOS sandbox-exec; there is no unsandboxed run")
    venv = work_dir / "venv"
    shutil.rmtree(venv, ignore_errors=True)
    out_dir.mkdir(parents=True)
    # `uv run` set VIRTUAL_ENV to the publisher's own environment; the recipe's is named here.
    inherited = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    sync_environment = {**inherited, "UV_PROJECT_ENVIRONMENT": str(venv)}
    try:
        run(sync_command(recipe, venv), env=sync_environment, check=True, timeout=1800)
        run(
            convert_command(recipe, venv, source_dir, out_dir, Path.home()),
            env=ENVIRONMENT,
            # The script starts in its output directory, which the profile lets it read:
            # under the hidden home, Python cannot even name any other working directory.
            cwd=out_dir,
            check=True,
            timeout=CONVERT_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.SubprocessError, OSError) as error:
        raise SandboxError(f"the conversion of {recipe.id} failed: {error}") from error
