"""`<id>.manifest.toml`, written from code: what was published and where it came from."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from publisher.download import sha256_of
from publisher.recipe import Recipe


@dataclass(frozen=True)
class FileInfo:
    name: str
    size: int
    sha256: str


def describe(directory: Path, names: tuple[str, ...]) -> list[FileInfo]:
    """Size and SHA-256 of each named file in `directory`."""
    return [FileInfo(n, (directory / n).stat().st_size, sha256_of(directory / n)) for n in names]


def inputs_sha256(recipe: Recipe) -> str:
    """One SHA-256 over every file of the recipe's directory (names and bytes, in name order).

    What a release was made from: the pinned sources, the conversion code and its locked
    environment are all in that directory. The same value means the same release would come out.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in recipe.directory.rglob("*") if p.is_file()):
        name = path.relative_to(recipe.directory).as_posix().encode()
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(sha256_of(path).encode())
    return digest.hexdigest()


def _text(value: str) -> str:
    return json.dumps(value)  # a JSON string is a valid TOML basic string


def render(
    recipe: Recipe, tag: str, commit: str, sources: list[FileInfo], files: list[FileInfo]
) -> str:
    """The manifest text. `sources` are the upstream files as checked, `files` what ships."""
    lines = [
        f"id = {_text(recipe.id)}",
        f"tag = {_text(tag)}",
        f"license = {_text(recipe.license)}",
        f"recipe_commit = {_text(commit)}",
        f"inputs_sha256 = {_text(inputs_sha256(recipe))}",
    ]
    for info, source in zip(sources, recipe.sources, strict=True):
        lines += ["", "[[source]]", f"name = {_text(info.name)}"]
        if source.url:
            lines.append(f"url = {_text(source.url)}")
        if source.revision:
            lines.append(f"revision = {_text(source.revision)}")
        lines += [f"bytes = {info.size}", f"sha256 = {_text(info.sha256)}"]
    for info in files:
        lines += [
            "", "[[file]]", f"name = {_text(info.name)}",
            f"bytes = {info.size}", f"sha256 = {_text(info.sha256)}",
        ]  # fmt: skip
    return "\n".join(lines) + "\n"
