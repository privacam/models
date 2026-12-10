"""The publish flow: check, download, convert, verify, describe, ask, and only then upload."""

import enum
import re
import shutil
import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from publisher import download, manifest, parity, recipe, sandbox

REPO = "privacam/models"


class PublishError(Exception):
    """Anything that stops a publish; nothing has left the Mac when this is raised."""


STOPS = (
    PublishError,
    recipe.RecipeError,
    download.DownloadError,
    sandbox.SandboxError,
    parity.ParityError,
)
"""Every error that ends one model's publish."""


class Outcome(enum.Enum):
    """How a publish ended without an error."""

    CREATED = "created"
    DECLINED = "declined"
    UNCHANGED = "unchanged"


@dataclass
class Tools:
    """Everything the flow does to the outside, so a test can replace each piece."""

    fetch: download.Fetch
    run: sandbox.Run
    ask: Callable[[str], bool]
    say: Callable[[str], None]
    git: Callable[[list[str]], str]
    platform: str


def _recipe_commit(git: Callable[[list[str]], str]) -> str:
    try:
        changes = git(["status", "--porcelain"]).splitlines()
        if changes:
            listed = "\n".join(f"  {line}" for line in changes)
            raise PublishError(
                "Nothing was uploaded: a release names the commit it was made from, and these "
                f"changes are not committed:\n{listed}\n"
                "Commit them (git add, git commit, git push) or discard them, then run this again."
            )
        return git(["rev-parse", "HEAD"]).strip()
    except (subprocess.SubprocessError, OSError) as error:
        raise PublishError(f"cannot read the recipe commit: {error}") from error


def _gh(tools: Tools, arguments: list[str]) -> str:
    """Run a read-only `gh` command and return its output."""
    try:
        done = tools.run(["gh", *arguments], check=True, capture_output=True, text=True)
    except (subprocess.SubprocessError, OSError) as error:
        raise PublishError(f"gh could not read {REPO}: {error}") from error
    return done.stdout or ""


def _published(model_id: str, tools: Tools) -> list[int]:
    """The release numbers `<id>-v<n>` that are published, ascending.

    A draft is not one: an upload that was interrupted leaves a draft that may hold only
    some of the files.
    """
    tags = _gh(tools, ["release", "list", "--repo", REPO, "--limit", "1000", "--exclude-drafts",
                       "--json", "tagName", "--jq", ".[].tagName"])  # fmt: skip
    pattern = re.compile(re.escape(model_id) + r"-v([0-9]+)")
    return sorted(int(m.group(1)) for t in tags.split() if (m := pattern.fullmatch(t)))


def _inputs_of(model_id: str, number: int, tools: Tools) -> str | None:
    """The `inputs_sha256` a release's manifest records (None: it records none)."""
    text = _gh(tools, ["release", "download", f"{model_id}-v{number}", "--repo", REPO,
                       "--pattern", f"{model_id}.manifest.toml", "--output", "-"])  # fmt: skip
    try:
        value = tomllib.loads(text).get("inputs_sha256")
    except tomllib.TOMLDecodeError as error:
        raise PublishError(
            f"the manifest of {model_id}-v{number} is not readable: {error}"
        ) from error
    return value if isinstance(value, str) else None


def _collect(directory: Path, names: tuple[str, ...], destination: Path) -> None:
    """Copy the recipe's outputs (and only those) as regular files, never through a link."""
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise PublishError(f"the conversion did not produce a regular file {name}")
        shutil.copyfile(path, destination / name)


def _check_parity(
    spec: recipe.Recipe, converted: Path, published: Path, say: Callable[[str], None]
) -> None:
    for check in spec.parity:
        reference = (converted / check.reference).resolve()
        if not reference.is_relative_to(converted.resolve()) or not reference.is_file():
            raise PublishError(f"the parity reference {check.reference} is missing or outside")
        lowest = parity.check(published / check.file, reference, check)
        say(f"parity {check.file}: lowest cosine {lowest:.9f} (needs {check.threshold})")


def publish(model_id: str, release: int | None, root: Path, tools: Tools) -> Outcome:
    """Prepare `<model_id>-v<release>` and upload it with `gh` only after the owner says yes.

    `release` None means the next number after the latest published one. When the latest
    release was made from the same recipe directory (`inputs_sha256`), nothing is downloaded,
    converted or uploaded and the outcome is UNCHANGED. Returns CREATED, or DECLINED when the
    owner said no (the staged files are then deleted and nothing was uploaded). Raises
    PublishError, RecipeError, DownloadError, SandboxError or ParityError, each before
    anything is uploaded.
    """
    if release is not None and release < 1:
        raise PublishError("the release number starts at 1")
    commit = _recipe_commit(tools.git)
    spec = recipe.load(root / "recipes", model_id)
    recipe.refuse_unconfirmed_license(spec)
    existing = _published(model_id, tools)
    if existing and _inputs_of(model_id, existing[-1], tools) == manifest.inputs_sha256(spec):
        tools.say(f"{model_id}-v{existing[-1]} was made from this recipe: nothing to do")
        return Outcome.UNCHANGED
    if release is None:
        release = existing[-1] + 1 if existing else 1
    elif release in existing:
        raise PublishError(f"{model_id}-v{release} already exists")
    tag = f"{model_id}-v{release}"

    source_dir = download.obtain_sources(spec, root / "downloads", tools.fetch)
    work = root / "work" / model_id
    shutil.rmtree(work, ignore_errors=True)
    published = work / "release"
    published.mkdir(parents=True)

    if spec.kind == "as-downloaded":
        download.stage_copy(source_dir, spec.outputs, published)
    else:
        converted = work / "converted"
        sandbox.run_conversion(spec, source_dir, converted, work, tools.run, tools.platform)
        _collect(converted, spec.outputs, published)
        _check_parity(spec, converted, published, tools.say)

    license_name = recipe.license_asset(spec)
    shutil.copyfile(spec.directory / recipe.LICENSE_FILE, published / license_name)
    shipped = (*spec.outputs, license_name)

    sources = manifest.describe(source_dir, tuple(s.name for s in spec.sources))
    files = manifest.describe(published, shipped)
    manifest_name = f"{model_id}.manifest.toml"
    (published / manifest_name).write_text(
        manifest.render(spec, tag, commit, sources, files), encoding="utf-8"
    )
    listing = manifest.describe(published, (*shipped, manifest_name))

    tools.say(f"release {tag} would contain:")
    for info in listing:
        tools.say(f"  {info.size:>13,} bytes  {info.sha256}  {info.name}")
    if not tools.ask(f"Create the GitHub release {tag} on {REPO}?"):
        shutil.rmtree(work)
        tools.say("not published; nothing left this Mac")
        return Outcome.DECLINED

    command = [
        "gh", "release", "create", tag, *(str(published / i.name) for i in listing),
        "--repo", REPO, "--title", tag,
        "--notes", f"{model_id}, release {release}. {manifest_name} lists every file's SHA-256.",
    ]  # fmt: skip
    total = sum(info.size for info in listing)
    tools.say(f"uploading {total:,} bytes; this can take minutes")
    try:
        tools.run(command, check=True)
    except (subprocess.SubprocessError, OSError) as error:
        raise PublishError(f"gh could not create the release: {error}") from error
    return Outcome.CREATED


@dataclass(frozen=True)
class Summary:
    """The model ids of a `publish_all`, by how each one ended."""

    created: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    declined: tuple[str, ...] = ()
    unlicensed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()


def publish_all(root: Path, tools: Tools) -> Summary:
    """Publish every recipe, in name order, each as `publish` does with the next release number.

    A model whose latest release was made from its recipe is left alone, one whose license is
    not confirmed is skipped, and each release is asked for on its own. A model that stops with
    an error is reported and the rest still run.
    """
    _recipe_commit(tools.git)  # an uncommitted tree stops the run before any model
    ended: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    for path in sorted((root / "recipes").glob("*/recipe.toml")):
        model_id = path.parent.name
        tools.say(f"== {model_id}")
        try:
            if not recipe.load(root / "recipes", model_id).license_confirmed:
                tools.say("skipped: its license is not confirmed")
                ended.setdefault("unlicensed", []).append(model_id)
                continue
            outcome = publish(model_id, None, root, tools).value
        except STOPS as error:
            tools.say(f"error: {error}")
            errors[model_id] = str(error)
            outcome = "failed"
        ended.setdefault(outcome, []).append(model_id)
    summary = Summary(**{key: tuple(ids) for key, ids in ended.items()})
    tools.say("== summary")
    for key, ids in vars(summary).items():
        if ids:
            tools.say(f"{key}: {', '.join(ids)}")
    for model_id, message in errors.items():
        tools.say(f"\nwhy {model_id} failed:\n{message}")
    return summary
