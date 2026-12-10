from pathlib import Path

import numpy as np
import pytest

from publisher import __main__, download, manifest, parity, recipe, release, sandbox
from tests.helpers import (
    Fakes,
    as_downloaded_body,
    converted_body,
    write_recipe,
)


def _root(tmp_path, model_id="m", body=None, convert=False):
    write_recipe(tmp_path, model_id, body or as_downloaded_body(), convert)
    return tmp_path


def _not_gh(fakes):
    """The commands that are not `gh` reads or creates: nothing was converted."""
    return [c for c in fakes.commands if c[0] != "gh"]


def test_yes_creates_the_release_with_the_files_and_the_manifest(tmp_path):
    root, fakes = _root(tmp_path), Fakes(answer=True)
    assert release.publish("m", 3, root, fakes.tools()) is release.Outcome.CREATED
    (call,) = fakes.gh_calls()
    assert call[:4] == ["gh", "release", "create", "m-v3"]
    assert [Path(f).name for f in call[4:7]] == ["m.onnx", "m.LICENSE.txt", "m.manifest.toml"]
    assert call[call.index("--repo") + 1] == "privacam/models"
    listing = "\n".join(fakes.said)
    assert "m.onnx" in listing and "m.manifest.toml" in listing
    assert fakes.questions == ["Create the GitHub release m-v3 on privacam/models?"]


def test_no_runs_no_gh_and_leaves_nothing_staged(tmp_path):
    root, fakes = _root(tmp_path), Fakes(answer=False)
    assert release.publish("m", 1, root, fakes.tools()) is release.Outcome.DECLINED
    assert fakes.gh_calls() == [] and _not_gh(fakes) == []
    assert not (root / "work").exists() or not any((root / "work").iterdir())


def test_the_manifest_is_written_with_the_commit_and_hashes(tmp_path):
    import tomllib

    root, fakes = _root(tmp_path), Fakes()
    release.publish("m", 1, root, fakes.tools())
    path = next(a for a in fakes.gh_calls()[0] if a.endswith("m.manifest.toml"))
    data = tomllib.loads(Path(path).read_text())
    assert data["recipe_commit"] == "0123456789abcdef0123456789abcdef01234567"
    assert data["file"][0]["name"] == "m.onnx" and data["tag"] == "m-v1"


def test_an_unconfirmed_license_stops_before_anything_is_downloaded(tmp_path):
    root = _root(tmp_path, body=as_downloaded_body(confirmed=False))
    fakes = Fakes()
    with pytest.raises(recipe.RecipeError, match="license"):
        release.publish("m", 1, root, fakes.tools())
    assert fakes.fetched == [] and _not_gh(fakes) == [] and fakes.questions == []


def test_a_refused_hash_stops_the_publish_and_asks_nothing(tmp_path):
    root, fakes = _root(tmp_path), Fakes(payload=b"tampered")
    with pytest.raises(download.DownloadError):
        release.publish("m", 1, root, fakes.tools())
    assert fakes.questions == [] and _not_gh(fakes) == []


def test_a_dirty_tree_is_refused_before_a_download(tmp_path):
    root, fakes = _root(tmp_path), Fakes(dirty=True)
    with pytest.raises(release.PublishError, match="commit"):
        release.publish("m", 1, root, fakes.tools())
    assert fakes.fetched == []


def test_release_numbers_start_at_one(tmp_path):
    with pytest.raises(release.PublishError):
        release.publish("m", 0, _root(tmp_path), Fakes().tools())


def test_a_failing_gh_is_reported(tmp_path):
    import subprocess

    root, fakes = _root(tmp_path), Fakes()

    def failing(command, **kwargs):
        if command[:3] != ["gh", "release", "create"]:
            return fakes.run(command, **kwargs)
        raise subprocess.CalledProcessError(1, command)

    tools = fakes.tools()
    tools.run = failing
    with pytest.raises(release.PublishError, match="gh could not"):
        release.publish("m", 1, root, tools)


def test_a_converted_model_runs_sandboxed_then_passes_parity(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes()
    assert release.publish("m", 1, root, fakes.tools()) is release.Outcome.CREATED
    assert [c[0] for c in fakes.commands] == ["gh", "uv", "/usr/bin/sandbox-exec", "gh"]
    assert any("parity m.onnx: lowest cosine" in line for line in fakes.said)


def test_a_conversion_that_fails_parity_stops_the_publish(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes()
    fakes.convert_weights = np.eye(3) + 0.2
    with pytest.raises(parity.ParityError):
        release.publish("m", 1, root, fakes.tools())
    assert fakes.gh_calls() == [] and fakes.questions == []


def test_an_output_that_is_a_link_is_refused(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes()
    fakes.symlink_output = True
    with pytest.raises(release.PublishError, match="regular file"):
        release.publish("m", 1, root, fakes.tools())
    assert fakes.gh_calls() == []


def test_a_converted_model_on_another_system_is_refused(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes()
    with pytest.raises(sandbox.SandboxError):
        release.publish("m", 1, root, fakes.tools(platform="linux"))
    assert _not_gh(fakes) == []


def test_a_model_made_from_the_same_recipe_is_not_downloaded_or_published_again(tmp_path):
    root = _root(tmp_path)
    fakes = Fakes(releases={"m-v1": ""})
    fakes.releases["m-v1"] = fakes.inputs_manifest(root, "m")
    assert release.publish("m", None, root, fakes.tools()) is release.Outcome.UNCHANGED
    assert fakes.fetched == [] and fakes.questions == [] and fakes.gh_calls() == []
    assert _not_gh(fakes) == [] and not (root / "work").exists()
    assert any("nothing to do" in line for line in fakes.said)


def test_an_unchanged_converted_model_is_not_converted_again(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes(releases={"m-v4": ""})
    fakes.releases["m-v4"] = fakes.inputs_manifest(root, "m")
    assert release.publish("m", None, root, fakes.tools()) is release.Outcome.UNCHANGED
    assert _not_gh(fakes) == []


def test_a_changed_recipe_file_makes_the_next_release(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes(releases={"m-v1": "", "m-v2": "", "other-v9": ""})
    old = fakes.inputs_manifest(root, "m")
    (root / "recipes" / "m" / "convert.py").write_text("# changed\n", encoding="utf-8")
    fakes.releases["m-v1"] = fakes.releases["m-v2"] = old
    fakes.releases["other-v9"] = old
    assert release.publish("m", None, root, fakes.tools()) is release.Outcome.CREATED
    assert fakes.gh_calls()[0][3] == "m-v3"


def test_only_the_latest_release_counts(tmp_path):
    """Going back to an older recipe after a newer release is a change, not a repeat."""
    root = _root(tmp_path)
    fakes = Fakes(releases={"m-v1": "", "m-v2": 'inputs_sha256 = "' + "0" * 64 + '"\n'})
    fakes.releases["m-v1"] = fakes.inputs_manifest(root, "m")
    assert release.publish("m", None, root, fakes.tools()) is release.Outcome.CREATED
    assert fakes.gh_calls()[0][3] == "m-v3"


def test_a_release_whose_manifest_records_no_inputs_is_not_a_match(tmp_path):
    root = _root(tmp_path)
    fakes = Fakes(releases={"m-v1": 'id = "m"\n'})
    assert release.publish("m", None, root, fakes.tools()) is release.Outcome.CREATED


def test_the_first_release_is_number_one(tmp_path):
    fakes = Fakes()
    release.publish("m", None, _root(tmp_path), fakes.tools())
    assert fakes.gh_calls()[0][3] == "m-v1"


def test_a_release_number_that_exists_is_refused_before_a_download(tmp_path):
    root = _root(tmp_path)
    fakes = Fakes(releases={"m-v2": 'id = "m"\n'})
    with pytest.raises(release.PublishError, match="already exists"):
        release.publish("m", 2, root, fakes.tools())
    assert fakes.fetched == []


def test_a_release_list_that_cannot_be_read_stops_the_publish(tmp_path):
    import subprocess

    root, fakes = _root(tmp_path), Fakes()

    def failing(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    tools = fakes.tools()
    tools.run = failing
    with pytest.raises(release.PublishError, match="could not read"):
        release.publish("m", None, root, tools)
    assert fakes.fetched == []


def test_the_manifest_records_what_the_release_was_made_from(tmp_path):
    import tomllib

    root, fakes = _root(tmp_path), Fakes()
    release.publish("m", 1, root, fakes.tools())
    path = next(a for a in fakes.gh_calls()[0] if a.endswith("m.manifest.toml"))
    expected = manifest.inputs_sha256(recipe.load(root / "recipes", "m"))
    assert tomllib.loads(Path(path).read_text())["inputs_sha256"] == expected


def _three(tmp_path):
    for model_id in ("a", "b", "c"):
        write_recipe(tmp_path, model_id, as_downloaded_body())
    return tmp_path


def test_publish_all_releases_each_model_that_is_not_released(tmp_path):
    root = _three(tmp_path)
    fakes = Fakes(releases={"b-v1": ""})
    fakes.releases["b-v1"] = fakes.inputs_manifest(root, "b")
    summary = release.publish_all(root, fakes.tools())
    assert summary == release.Summary(created=("a", "c"), unchanged=("b",))
    assert [c[3] for c in fakes.gh_calls()] == ["a-v1", "c-v1"]
    assert len(fakes.questions) == 2
    assert fakes.said[-3:] == ["== summary", "created: a, c", "unchanged: b"]


def test_publish_all_skips_an_unconfirmed_license_and_goes_on_past_a_failure(tmp_path):
    write_recipe(tmp_path, "a", as_downloaded_body(confirmed=False))
    write_recipe(tmp_path, "b", as_downloaded_body(sha256="0" * 64))
    write_recipe(tmp_path, "c", as_downloaded_body())
    fakes = Fakes()
    summary = release.publish_all(tmp_path, fakes.tools())
    assert summary == release.Summary(created=("c",), unlicensed=("a",), failed=("b",))
    assert [c[3] for c in fakes.gh_calls()] == ["c-v1"]


def test_publish_all_uploads_nothing_the_owner_declines(tmp_path):
    root, fakes = _three(tmp_path), Fakes(answer=False)
    summary = release.publish_all(root, fakes.tools())
    assert summary.declined == ("a", "b", "c") and fakes.gh_calls() == []


def test_a_draft_left_by_an_interrupted_upload_is_not_a_release(tmp_path):
    root, fakes = _root(tmp_path), Fakes()
    fakes.drafts = ("m-v1",)
    assert release.publish("m", None, root, fakes.tools()) is release.Outcome.CREATED
    assert fakes.gh_calls()[0][3] == "m-v1"


def test_yes_uploads_without_reading_the_terminal(monkeypatch, capsys):
    seen = {}

    def publish_all(root, tools):
        seen["answer"] = tools.ask("Create it?")
        return release.Summary()

    def no_input(prompt):
        raise AssertionError("asked the terminal")

    monkeypatch.setattr(release, "publish_all", publish_all)
    monkeypatch.setattr("builtins.input", no_input)
    assert __main__.main(["publish-all", "--yes"]) == 0
    assert seen["answer"] is True
    assert "Create it? yes (--yes)" in capsys.readouterr().out


def test_without_yes_the_terminal_is_asked_and_no_is_the_default(monkeypatch):
    seen = {}

    def publish_all(root, tools):
        seen["answer"] = tools.ask("Create it?")
        return release.Summary()

    monkeypatch.setattr(release, "publish_all", publish_all)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert __main__.main(["publish-all"]) == 0
    assert seen["answer"] is False


def test_the_recipe_environment_does_not_inherit_the_publishers_virtualenv(tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/.venv")
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes()
    release.publish("m", 1, root, fakes.tools())
    commands = zip(fakes.commands, fakes.environments, strict=True)
    (environment,) = [env for command, env in commands if command[0] == "uv"]
    assert "VIRTUAL_ENV" not in environment
    assert environment["UV_PROJECT_ENVIRONMENT"].endswith("work/m/venv")


def test_the_conversion_starts_in_a_directory_it_can_read(tmp_path):
    root = _root(tmp_path, body=converted_body(), convert=True)
    fakes = Fakes()
    release.publish("m", 1, root, fakes.tools())
    out = root / "work" / "m" / "converted"
    assert fakes.conversion_cwd == out
    (profile,) = [c[2] for c in fakes.commands if c[0] == "/usr/bin/sandbox-exec"]
    assert f'(allow file-read-data (subpath "{out.resolve()}"))' in profile


def test_the_release_carries_the_license_text_and_lists_it(tmp_path):
    import tomllib

    root, fakes = _root(tmp_path), Fakes()
    release.publish("m", 1, root, fakes.tools())
    files = {Path(a).name: Path(a) for a in fakes.gh_calls()[0] if "/release/" in a}
    assert files["m.LICENSE.txt"].read_text() == "a license\n"
    listed = tomllib.loads(files["m.manifest.toml"].read_text())["file"]
    assert [f["name"] for f in listed] == ["m.onnx", "m.LICENSE.txt"]


def test_a_model_without_its_license_text_is_not_published(tmp_path):
    root, fakes = _root(tmp_path), Fakes()
    (root / "recipes" / "m" / "LICENSE.txt").unlink()
    with pytest.raises(recipe.RecipeError, match="license text"):
        release.publish("m", 1, root, fakes.tools())
    assert fakes.fetched == [] and fakes.gh_calls() == []


def test_every_confirmed_recipe_has_its_license_text():
    recipes = Path(__file__).resolve().parent.parent / "recipes"
    for path in recipes.glob("*/recipe.toml"):
        spec = recipe.load(recipes, path.parent.name)
        if spec.license_confirmed:
            text = (spec.directory / recipe.LICENSE_FILE).read_text(encoding="utf-8")
            assert text.startswith("Model: ") and "License: " in text, spec.id


def test_a_dirty_tree_error_names_the_files_and_what_to_do(tmp_path):
    root, fakes = _root(tmp_path), Fakes(dirty=True)
    with pytest.raises(release.PublishError) as stopped:
        release.publish("m", 1, root, fakes.tools())
    message = str(stopped.value)
    assert "\n   M recipes\n" in message
    assert "Nothing was uploaded" in message and "git commit" in message


def test_publish_all_stops_on_a_dirty_tree_before_any_model(tmp_path):
    root, fakes = _three(tmp_path), Fakes(dirty=True)
    with pytest.raises(release.PublishError, match="not committed"):
        release.publish_all(root, fakes.tools())
    assert fakes.said == [] and fakes.commands == [] and fakes.fetched == []


def test_the_command_line_reports_a_dirty_tree_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(__main__, "ROOT", tmp_path)  # never the real recipes
    monkeypatch.setattr(__main__, "_git", lambda arguments: " M recipes\n")
    assert __main__.main(["publish-all"]) == 1
    out = capsys.readouterr()
    assert out.out == "" and out.err.count("not committed") == 1


def test_publish_all_repeats_each_error_in_its_summary(tmp_path):
    root, fakes = _root(tmp_path), Fakes(payload=b"tampered")
    release.publish_all(root, fakes.tools())
    summary = "\n".join(fakes.said[fakes.said.index("== summary") :])
    assert "why m failed" in summary and "SHA-256" in summary
