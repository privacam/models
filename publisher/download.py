"""Download an upstream file and check its SHA-256 before anything uses it."""

import hashlib
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO

from publisher.recipe import Recipe, Source

CHUNK = 1 << 20
TIMEOUT_SECONDS = 60

Fetch = Callable[[str, Path, int], None]
"""Writes the body of an https URL to a path, at most `max_bytes`; raises DownloadError."""


class DownloadError(Exception):
    """A file that could not be fetched or did not match its pin."""


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to https."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise DownloadError("a redirect left https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def copy_capped(reader: IO[bytes], destination: Path, max_bytes: int) -> None:
    """Copy `reader` to `destination`, failing if it is longer than `max_bytes`."""
    written = 0
    with destination.open("wb") as out:
        while chunk := reader.read(CHUNK):
            written += len(chunk)
            if written > max_bytes:
                raise DownloadError(f"larger than the limit of {max_bytes} bytes")
            out.write(chunk)


def fetch_https(url: str, destination: Path, max_bytes: int) -> None:
    """The real downloader: urllib, https only, no credentials, a size cap."""
    if not url.startswith("https://"):
        raise DownloadError("only https is fetched")
    opener = urllib.request.build_opener(_HttpsOnly)
    try:
        with opener.open(url, timeout=TIMEOUT_SECONDS) as response:
            copy_capped(response, destination, max_bytes)
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        raise DownloadError(f"could not download {url}: {error}") from error


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file, as 64 lowercase hex digits."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(source: Source, path: Path) -> None:
    if path.stat().st_size > source.max_bytes:
        raise DownloadError(f"{source.name} is larger than its limit")
    if sha256_of(path) != source.sha256:
        raise DownloadError(f"{source.name} does not match its SHA-256 pin")


def obtain_sources(recipe: Recipe, downloads: Path, fetch: Fetch) -> Path:
    """Put every source of `recipe` in `downloads/<id>/`, each checked against its pin.

    A file already there is kept only if it matches; a file that does not match is deleted
    and the call fails. A source without a url must have been placed by the owner.
    Returns the directory.
    """
    directory = downloads / recipe.id
    directory.mkdir(parents=True, exist_ok=True)
    for source in recipe.sources:
        path = directory / source.name
        if not path.exists():
            if source.url is None:
                raise DownloadError(f"place {source.name} in {directory} by hand")
            partial = path.with_name(path.name + ".part")
            try:
                fetch(source.url, partial, source.max_bytes)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        try:
            _verify(source, path)
        except DownloadError:
            path.unlink()
            raise
    return directory


def stage_copy(source_dir: Path, names: tuple[str, ...], staging: Path) -> None:
    """Copy the named files from `source_dir` to `staging`, unchanged."""
    for name in names:
        shutil.copyfile(source_dir / name, staging / name)
