from pathlib import Path

import pytest

from publisher import recipe
from tests.helpers import as_downloaded_body, converted_body, write_recipe

REAL = Path(__file__).resolve().parent.parent / "recipes"
ALL = [p.name for p in sorted(REAL.iterdir()) if p.is_dir()]


def test_every_recipe_in_the_repo_is_valid():
    assert set(ALL) == {
        "yolox-nano", "yolox-tiny", "yolox-s", "yolox-m", "megadetector-v6",
        "plate-detector", "speciesnet-crop", "siglip2-picture", "siglip2-text",
    }  # fmt: skip
    for model_id in ALL:
        assert recipe.load(REAL, model_id).id == model_id


@pytest.mark.parametrize("model_id", ["speciesnet-crop"])
def test_models_with_unconfirmed_licenses_are_refused(model_id):
    with pytest.raises(recipe.RecipeError, match="license is not confirmed"):
        recipe.refuse_unconfirmed_license(recipe.load(REAL, model_id))


@pytest.mark.parametrize(
    "model_id",
    ["yolox-s", "megadetector-v6", "plate-detector", "siglip2-picture", "siglip2-text"],
)
def test_confirmed_licenses_pass(model_id):
    recipe.refuse_unconfirmed_license(recipe.load(REAL, model_id))


def test_the_picture_half_threshold_is_the_one_measured_in_474():
    assert recipe.load(REAL, "siglip2-picture").parity[0].threshold == 0.9999998


def test_a_source_hash_that_is_not_lowercase_hex_is_refused(tmp_path):
    write_recipe(tmp_path, "m", as_downloaded_body(sha256="A" * 64))
    with pytest.raises(recipe.RecipeError, match="sha256"):
        recipe.load(tmp_path / "recipes", "m")


def test_a_source_url_must_be_https(tmp_path):
    body = as_downloaded_body().replace("https://", "http://")
    write_recipe(tmp_path, "m", body)
    with pytest.raises(recipe.RecipeError, match="https"):
        recipe.load(tmp_path / "recipes", "m")


def test_a_converted_onnx_output_needs_a_parity_check(tmp_path):
    body = converted_body().split("[[parity]]")[0]
    write_recipe(tmp_path, "m", body, convert=True)
    with pytest.raises(recipe.RecipeError, match="no parity"):
        recipe.load(tmp_path / "recipes", "m")


def test_a_converted_recipe_needs_its_script(tmp_path):
    write_recipe(tmp_path, "m", converted_body(), convert=False)
    with pytest.raises(recipe.RecipeError, match=r"convert\.py"):
        recipe.load(tmp_path / "recipes", "m")


def test_a_source_name_cannot_leave_its_directory(tmp_path):
    write_recipe(tmp_path, "m", as_downloaded_body().replace('"m.onnx"', '"../m.onnx"'))
    with pytest.raises(recipe.RecipeError, match="plain file name"):
        recipe.load(tmp_path / "recipes", "m")


def test_the_id_must_match_the_directory(tmp_path):
    write_recipe(tmp_path, "m", as_downloaded_body())
    (tmp_path / "recipes" / "m" / "recipe.toml").write_text(
        as_downloaded_body().join(['id = "other"\n', ""]), encoding="utf-8"
    )
    with pytest.raises(recipe.RecipeError, match="id"):
        recipe.load(tmp_path / "recipes", "m")
