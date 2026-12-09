import io
import urllib.request

import pytest

from publisher import download, recipe
from tests.helpers import PAYLOAD, Fakes, as_downloaded_body, sha, write_recipe


def _recipe(tmp_path, **kwargs):
    write_recipe(tmp_path, "m", as_downloaded_body(**kwargs))
    return recipe.load(tmp_path / "recipes", "m")


def test_a_matching_download_is_kept(tmp_path):
    fakes = Fakes()
    directory = download.obtain_sources(_recipe(tmp_path), tmp_path / "d", fakes.fetch)
    assert (directory / "m.onnx").read_bytes() == PAYLOAD


def test_a_refused_hash_deletes_the_file_and_fails(tmp_path):
    fakes = Fakes(payload=b"tampered")
    with pytest.raises(download.DownloadError, match="SHA-256"):
        download.obtain_sources(_recipe(tmp_path), tmp_path / "d", fakes.fetch)
    assert not (tmp_path / "d" / "m" / "m.onnx").exists()
    assert not list((tmp_path / "d" / "m").glob("*.part"))


def test_a_file_already_there_is_checked_too(tmp_path):
    (tmp_path / "d" / "m").mkdir(parents=True)
    (tmp_path / "d" / "m" / "m.onnx").write_bytes(b"old and wrong")
    fakes = Fakes()
    with pytest.raises(download.DownloadError):
        download.obtain_sources(_recipe(tmp_path), tmp_path / "d", fakes.fetch)
    assert fakes.fetched == []


def test_a_source_without_a_url_must_be_placed_by_hand(tmp_path):
    spec = recipe.Recipe(
        "m", "converted", "x", True,
        (recipe.Source("a.pt", sha(b"a"), 10, None, None),), ("o",), (), tmp_path,
    )  # fmt: skip
    with pytest.raises(download.DownloadError, match="by hand"):
        download.obtain_sources(spec, tmp_path / "d", Fakes().fetch)
    (tmp_path / "d" / "m" / "a.pt").write_bytes(b"a")
    download.obtain_sources(spec, tmp_path / "d", Fakes().fetch)


def test_the_size_cap_stops_a_long_body(tmp_path):
    with pytest.raises(download.DownloadError, match="limit"):
        download.copy_capped(io.BytesIO(b"x" * 11), tmp_path / "f", 10)


def test_a_body_at_the_cap_is_written(tmp_path):
    download.copy_capped(io.BytesIO(b"x" * 10), tmp_path / "f", 10)
    assert (tmp_path / "f").stat().st_size == 10


def test_a_redirect_to_http_is_refused():
    handler = download._HttpsOnly()
    request = urllib.request.Request("https://a.invalid/x")
    with pytest.raises(download.DownloadError, match="redirect"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://a.invalid/y")


def test_only_https_is_fetched(tmp_path):
    with pytest.raises(download.DownloadError, match="https"):
        download.fetch_https("file:///etc/hosts", tmp_path / "f", 10)
