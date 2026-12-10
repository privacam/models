# Tasks for the publisher. `just test` and `just lint` need only `uv`.

default:
    @just --list

# Unit tests: fakes and tiny fixtures only, no network, no model weights.
test:
    uv run pytest -q

# Style, and every lock file in step with its pyproject.
lint:
    uv run ruff check .
    uv run ruff format --check .
    uv lock --check
    for recipe in recipes/*/pyproject.toml; do uv lock --check --project "$(dirname "$recipe")"; done

fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Convert (if needed), check and publish one model; asks before anything is uploaded unless
# `--yes`. Does nothing when the latest release was made from the same recipe; the release
# number defaults to one after the latest (`--release N` to choose).
[no-exit-message]
publish id *flags:
    uv run python -m publisher publish {{id}} {{flags}}

# Publish every model whose latest release was not made from its recipe; asks before each
# upload unless `--yes`.
[no-exit-message]
publish-all *flags:
    uv run python -m publisher publish-all {{flags}}
