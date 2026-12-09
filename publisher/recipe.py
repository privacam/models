"""A recipe: where a model comes from, what is published, and how it is checked."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
KINDS = ("as-downloaded", "converted")


class RecipeError(Exception):
    """A recipe that is missing, malformed or not allowed to be published."""


@dataclass(frozen=True)
class Source:
    """One upstream file: checked against `sha256` before anything reads it."""

    name: str
    sha256: str
    max_bytes: int
    url: str | None
    revision: str | None


@dataclass(frozen=True)
class Parity:
    """The check that a converted file still answers like the original."""

    file: str
    reference: str
    threshold: float


@dataclass(frozen=True)
class Recipe:
    id: str
    kind: str
    license: str
    license_confirmed: bool
    sources: tuple[Source, ...]
    outputs: tuple[str, ...]
    parity: tuple[Parity, ...]
    directory: Path


def _plain_name(name: object, what: str) -> str:
    if not isinstance(name, str) or not name or name != Path(name).name or name.startswith("."):
        raise RecipeError(f"{what} must be a plain file name")
    return name


def _source(table: dict) -> Source:
    name = _plain_name(table.get("name"), "a source name")
    sha256 = table.get("sha256")
    if not isinstance(sha256, str) or not SHA256_PATTERN.fullmatch(sha256):
        raise RecipeError(f"source {name}: sha256 must be 64 lowercase hex digits")
    max_bytes = table.get("bytes")
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise RecipeError(f"source {name}: bytes must be a positive integer")
    url = table.get("url")
    if url is not None and not (isinstance(url, str) and url.startswith("https://")):
        raise RecipeError(f"source {name}: url must start with https://")
    return Source(name, sha256, max_bytes, url, table.get("revision"))


def _parity(table: dict) -> Parity:
    threshold = table.get("threshold")
    if not isinstance(threshold, float) or not 0.0 < threshold <= 1.0:
        raise RecipeError("a parity threshold must be a float above 0 and at most 1")
    reference = table.get("reference")
    if (
        not isinstance(reference, str)
        or Path(reference).is_absolute()
        or ".." in Path(reference).parts
    ):
        raise RecipeError("a parity reference must be a relative path inside the output")
    return Parity(_plain_name(table.get("file"), "a parity file"), reference, threshold)


def load(recipes_dir: Path, model_id: str) -> Recipe:
    """Read and validate `recipes/<model_id>/recipe.toml`.

    Raises RecipeError for anything missing or inconsistent. It does not check the
    license: `refuse_unconfirmed_license` does, before anything is downloaded.
    """
    if not ID_PATTERN.fullmatch(model_id):
        raise RecipeError("a model id is lowercase letters, digits and dashes")
    directory = recipes_dir / model_id
    try:
        data = tomllib.loads((directory / "recipe.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise RecipeError(f"cannot read the recipe of {model_id}: {error}") from error
    if data.get("id") != model_id:
        raise RecipeError("the recipe's id must equal its directory name")
    kind = data.get("kind")
    if kind not in KINDS:
        raise RecipeError(f"kind must be one of: {', '.join(KINDS)}")
    confirmed = data.get("license_confirmed")
    if not isinstance(confirmed, bool) or not isinstance(data.get("license"), str):
        raise RecipeError("license (text) and license_confirmed (true or false) are required")
    sources = tuple(_source(t) for t in data.get("source", []))
    if not sources:
        raise RecipeError("a recipe needs at least one source")
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise RecipeError("source names must be unique")
    outputs = tuple(_plain_name(t.get("name"), "an output name") for t in data.get("output", []))
    parity = tuple(_parity(t) for t in data.get("parity", []))
    if kind == "as-downloaded":
        if outputs or parity or any(s.url is None for s in sources):
            raise RecipeError("an as-downloaded recipe has only sources with a url")
        outputs = tuple(names)
    else:
        if not outputs or not (directory / "convert.py").is_file():
            raise RecipeError("a converted recipe needs outputs and a convert.py")
        for output in outputs:
            if output.endswith(".onnx") and output not in {p.file for p in parity}:
                raise RecipeError(f"{output} is converted and has no parity check")
        if any(p.file not in outputs for p in parity):
            raise RecipeError("a parity check names a file that is not an output")
    return Recipe(model_id, kind, data["license"], confirmed, sources, outputs, parity, directory)


LICENSE_FILE = "LICENSE.txt"
"""The license text beside a recipe, published with its model as `<id>.LICENSE.txt`."""


def license_asset(recipe: Recipe) -> str:
    """The name the license file has in a release."""
    return f"{recipe.id}.{LICENSE_FILE}"


def refuse_unconfirmed_license(recipe: Recipe) -> None:
    """Raise RecipeError unless the recipe's license allows redistribution.

    A confirmed one also needs its text: no model is published without its license.
    """
    if recipe.license_confirmed and not (recipe.directory / LICENSE_FILE).is_file():
        raise RecipeError(f"{recipe.id} needs its license text in {LICENSE_FILE}")
    if not recipe.license_confirmed:
        raise RecipeError(
            f"{recipe.id} is not published: its license is not confirmed "
            "(license_confirmed = false in its recipe)"
        )
