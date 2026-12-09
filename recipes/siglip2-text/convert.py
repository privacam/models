"""Convert SigLIP 2's text half (safetensors) to ONNX, with the tokenizer and the score terms.

Usage: convert.py SOURCE_DIR OUTPUT_DIR

Runs only inside the publisher's sandbox: no network, an empty environment, writes only to
OUTPUT_DIR. SOURCE_DIR holds model.safetensors, config.json and tokenizer.json, checked by
the publisher.

The graph takes ids 1x64 (int64) and gives one unit-length embedding. Also writes
tokenizer.json (copied), score.json (`scale` = exp(logit_scale), `bias` = logit_bias, in
float32 as the model stores them) and parity/siglip2_text.npz (inputs and the original
embeddings).
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from transformers import SiglipModel

SEQUENCE_LENGTH = 64


class TextHalf(torch.nn.Module):
    """The text tower and its head, followed by an L2 normalization."""

    def __init__(self, model: SiglipModel) -> None:
        super().__init__()
        self.text = model.text_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pooled = self.text(input_ids=input_ids).pooler_output
        return pooled / pooled.norm(dim=-1, keepdim=True)


def main(source: Path, out: Path) -> None:
    # Eager attention in float32: the inference engine that runs the file reads this form.
    model = SiglipModel.from_pretrained(
        source,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    text = TextHalf(model).eval()

    path = out / "siglip2_text.onnx"
    torch.onnx.export(
        text,
        torch.zeros(1, SEQUENCE_LENGTH, dtype=torch.int64),
        str(path),
        input_names=["ids"],
        output_names=["embedding"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))

    shutil.copyfile(source / "tokenizer.json", out / "tokenizer.json")
    score = {
        "scale": float(model.logit_scale.exp().item()),
        "bias": float(model.logit_bias.item()),
    }
    (out / "score.json").write_text(json.dumps(score) + "\n")

    generator = torch.Generator().manual_seed(0)
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (4, SEQUENCE_LENGTH), generator=generator)
    with torch.no_grad():
        embedding = text(ids)
    (out / "parity").mkdir()
    np.savez(
        out / "parity" / "siglip2_text.npz",
        **{"in.ids": ids.numpy(), "out.embedding": embedding.numpy()},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
