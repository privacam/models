"""Convert SpeciesNet's crop classifier (a PyTorch pickle) to ONNX.

Usage: convert.py SOURCE_DIR OUTPUT_DIR

Runs only inside the publisher's sandbox: no network, an empty environment, writes only to
OUTPUT_DIR. SOURCE_DIR holds classifier.pt and labels.txt, whose SHA-256 the publisher
checked before this started. torch.load of the pickle runs its code, which is why.

Writes the ONNX file, classes.txt (one cleaned class name per line, in output order) and
parity/speciesnet_crop.npz (inputs and the original model's logits, for the parity check).
"""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import onnx
import torch

ONNX_NAME = "speciesnet_crop_v4_0_3a.onnx"
CLASS_COUNT = 2498


def clean(text: str) -> str:
    """Lowercase ASCII with only a-z 0-9 space _ - kept."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    ascii_text = ascii_text.lower().replace("'", "").replace("/", " ")
    return " ".join(re.sub(r"[^a-z0-9 _-]", " ", ascii_text).split())


def class_name(line: str) -> str:
    """The last `;` field, or "genus species" when a label has no common name."""
    fields = line.rstrip("\n").split(";")
    return clean(fields[-1] if fields[-1].strip() else f"{fields[4]} {fields[5]}")


def main(source: Path, out: Path) -> None:
    model = torch.load(source / "classifier.pt", map_location="cpu", weights_only=False).eval()
    path = out / ONNX_NAME
    torch.onnx.export(
        model,
        torch.zeros(1, 480, 480, 3),
        str(path),
        input_names=["pixels"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))

    lines = (source / "labels.txt").read_text(encoding="utf-8").splitlines()
    if len(lines) != CLASS_COUNT:
        raise SystemExit(f"labels.txt has {len(lines)} lines, expected {CLASS_COUNT}")
    (out / "classes.txt").write_text("\n".join(class_name(line) for line in lines) + "\n")

    generator = torch.Generator().manual_seed(0)
    pixels = torch.rand(4, 480, 480, 3, generator=generator)
    with torch.no_grad():
        logits = model(pixels)
    (out / "parity").mkdir()
    np.savez(
        out / "parity" / "speciesnet_crop.npz",
        **{"in.pixels": pixels.numpy(), "out.logits": logits.numpy()},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
