import socket
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from publisher import manifest, recipe, sandbox
from tests.helpers import Fakes, converted_body, write_recipe

REAL = Path(__file__).resolve().parent.parent / "recipes"
macos = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")


def test_the_manifest_parses_and_holds_sizes_hashes_source_and_commit(tmp_path):
    spec = recipe.load(REAL, "siglip2-text")
    (tmp_path / "f").write_bytes(b"abc")
    files = manifest.describe(tmp_path, ("f",))
    sources = [manifest.FileInfo(s.name, 7, "0" * 64) for s in spec.sources]
    text = manifest.render(spec, "siglip2-text-v1", "c" * 40, sources, files)
    data = tomllib.loads(text)
    assert data["id"] == "siglip2-text" and data["tag"] == "siglip2-text-v1"
    assert data["recipe_commit"] == "c" * 40
    assert data["file"] == [
        {
            "name": "f",
            "bytes": 3,
            "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        }
    ]
    assert data["source"][0]["revision"] == spec.sources[0].revision
    assert data["source"][0]["url"].startswith("https://huggingface.co/")


def test_a_license_with_quotes_stays_valid_toml(tmp_path):
    write_recipe(
        tmp_path, "m", converted_body().replace("Apache-2.0", 'say \\"hi\\"'), convert=True
    )
    spec = recipe.load(tmp_path / "recipes", "m")
    text = manifest.render(spec, "m-v1", "c" * 40, [manifest.FileInfo("in.bin", 1, "0" * 64)], [])
    assert tomllib.loads(text)["license"] == 'say "hi"'


def test_the_profile_denies_network_and_limits_writes(tmp_path):
    text = sandbox.profile(tmp_path / "out", [tmp_path / "src"], tmp_path)
    assert "(deny network*)" in text and "(deny file-write*)" in text
    assert text.index("(deny file-read-data") < text.index("(allow file-read-data")
    assert str((tmp_path / "out").resolve()) in text


def test_a_quote_in_a_path_cannot_break_the_profile(tmp_path):
    with pytest.raises(sandbox.SandboxError):
        sandbox.profile(tmp_path / 'a"b', [], None)


def test_the_conversion_gets_only_two_paths_an_isolated_python_and_no_environment(tmp_path):
    write_recipe(tmp_path, "m", converted_body(), convert=True)
    spec = recipe.load(tmp_path / "recipes", "m")
    fakes = Fakes()
    sandbox.run_conversion(
        spec, tmp_path / "src", tmp_path / "out", tmp_path / "w", fakes.run, "darwin"
    )
    sync, convert = fakes.commands
    assert sync[:2] == ["uv", "--no-config"] and "--frozen" in sync and "--no-build" in sync
    assert convert[0] == "/usr/bin/sandbox-exec"
    assert convert[3:] == [
        str(tmp_path / "w" / "venv" / "bin" / "python"), "-I",
        str(spec.directory / "convert.py"), str(tmp_path / "src"), str(tmp_path / "out"),
    ]  # fmt: skip
    assert fakes.environments[1] == {"PATH": "/usr/bin:/bin"}
    assert fakes.environments[0]["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / "w" / "venv")


def test_another_system_does_not_run_the_conversion_unsandboxed(tmp_path):
    write_recipe(tmp_path, "m", converted_body(), convert=True)
    spec = recipe.load(tmp_path / "recipes", "m")
    fakes = Fakes()
    with pytest.raises(sandbox.SandboxError, match="macOS"):
        sandbox.run_conversion(spec, tmp_path, tmp_path / "o", tmp_path, fakes.run, "linux")
    assert fakes.commands == []


def _sandboxed(tmp_path, out, hidden, readable, code):
    profile = sandbox.profile(out, readable, hidden)
    return subprocess.run(
        ["/usr/bin/sandbox-exec", "-p", profile, sys.executable, "-I", "-c", code],
        env=sandbox.ENVIRONMENT, capture_output=True, text=True, timeout=20, check=False,
    )  # fmt: skip


@macos
def test_the_real_sandbox_blocks_the_network_but_not_the_control(tmp_path):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    connect = f"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=2)"
    try:
        control = subprocess.run([sys.executable, "-I", "-c", connect], timeout=20, check=False)
        assert control.returncode == 0
        denied = _sandboxed(tmp_path, tmp_path, None, [], connect)
        assert denied.returncode != 0 and "PermissionError" in denied.stderr
    finally:
        server.close()


@macos
def test_the_real_sandbox_writes_only_in_the_output_and_hides_the_home(tmp_path):
    out, home = tmp_path / "out", tmp_path / "home"
    (home / "ok").mkdir(parents=True)
    out.mkdir()
    (home / "secret").write_text("s")
    (home / "ok" / "source").write_text("src")
    code = (
        f"import pathlib; pathlib.Path({str(out)!r}, 'a').write_text('x');"
        f"print(pathlib.Path({str(home / 'ok' / 'source')!r}).read_text());"
        "import sys\n"
        f"for p, w in (({str(home / 'secret')!r}, False), ({str(tmp_path / 'b')!r}, True)):\n"
        "    try:\n"
        "        open(p, 'w' if w else 'r').close()\n"
        "        print('allowed', p)\n"
        "    except PermissionError:\n"
        "        print('denied')\n"
    )
    done = _sandboxed(tmp_path, out, home, [home / "ok"], code)
    assert done.stdout.split() == ["src", "denied", "denied"], done.stderr
    assert (out / "a").read_text() == "x"
