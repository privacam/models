# privacam/models

Model files used by privacam, published as GitHub releases of this repository. Each model is
re-published unchanged or converted to ONNX, with its license and a manifest of SHA-256 hashes.

## Models

| id | published as | license |
|---|---|---|
| `yolox-nano`, `yolox-tiny`, `yolox-s`, `yolox-m` | as downloaded | Apache-2.0 |
| `megadetector-v6` | as downloaded | AGPL-3.0 (see Licenses) |
| `plate-detector` | as downloaded | MIT (see Licenses) |
| `siglip2-picture`, `siglip2-text` | converted to ONNX | Apache-2.0 |
| `speciesnet-crop` | converted to ONNX | Apache-2.0 |

## Licenses

Each model keeps its own license. A release ships it as `<id>.LICENSE.txt`: the model, where it
came from, what was changed and the full license text. A model without one cannot be published.

- MegaDetector v6: the MegaDetector model zoo states AGPL-3.0 for this model; its Zenodo record
  states CC-BY-4.0. It is published here as AGPL-3.0.
- Plate detector: published under its repository's MIT license. Its publisher states no separate
  license for the model file.

## Releases

A release is tagged `<id>-v<n>` and holds the model files, `<id>.LICENSE.txt` and
`<id>.manifest.toml`. The manifest names the license, the upstream sources and every file's size
and SHA-256. Check a download against it.

## Recipes

`recipes/<id>/recipe.toml` names each upstream file (`url`, `bytes` as the most a download may
write, `sha256`, and a pinned `revision` where the host has one), the files that ship
(`[[output]]`) and, for a converted model, one `[[parity]]` per `.onnx` output (`threshold`: the
lowest cosine accepted). A converted recipe also has:

- `convert.py SOURCE_DIR OUTPUT_DIR`: writes the outputs and `parity/<name>.npz` (arrays
  `in.<input name>` and `out.<output name>` from the original model).
- `pyproject.toml` and `uv.lock`: every package hash-locked, installed from the lock only.

## Publishing

```
just publish <id> [--release <n>] [--yes]
just publish-all [--yes]
```

Needs `uv`, `just`, a `gh` login that may write releases here, and macOS for converted models.

1. An uncommitted tree stops the run before anything else. A recipe with an unconfirmed license
   stops here. A recipe unchanged since its latest published release (the manifest's
   `inputs_sha256`) does nothing.
2. Each source is downloaded over https, with a size cap, and its SHA-256 is checked before
   anything reads it.
3. A converted model's `convert.py` runs under `sandbox-exec`: no network, an empty environment,
   writes only in its output directory. There is no unsandboxed fallback.
4. Each converted file is run in onnxruntime and compared with the original's outputs.
5. The files are listed with their hashes and uploaded after a yes (`--yes` skips the question).

An interrupted upload leaves a draft release, which is ignored; delete it with
`gh release delete <tag>`.

## Development

`just test` runs the tests (no network, no model weights) and `just lint` the style and lock
checks.
