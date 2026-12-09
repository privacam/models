"""Convert SigLIP 2's picture half (safetensors) to a half-precision ONNX file.

Usage: convert.py SOURCE_DIR OUTPUT_DIR

Runs only inside the publisher's sandbox: no network, an empty environment, writes only to
OUTPUT_DIR. SOURCE_DIR holds model.safetensors and config.json, checked by the publisher.

The graph takes pixels 1x3x224x224 (float32) and gives one unit-length embedding. Its
weights are stored in half precision (inputs and outputs stay float32) to stay under 256 MiB.
Also writes parity/siglip2_picture.npz: inputs and the original float32 embeddings.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from transformers import SiglipModel

# Weights with more elements than this are stored in half precision.
HALVE_ABOVE = 1024


class PictureHalf(torch.nn.Module):
    """The vision tower and its head, followed by an L2 normalization."""

    def __init__(self, model: SiglipModel) -> None:
        super().__init__()
        self.vision = model.vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pooled = self.vision(pixel_values=pixel_values).pooler_output
        return pooled / pooled.norm(dim=-1, keepdim=True)


def halve(model: onnx.ModelProto) -> onnx.ModelProto:
    """Store the large float weights as float16 and cast them back at the start of the graph.

    The casts come first, so the nodes stay in topological order, and the arithmetic stays
    in float32.
    """
    graph = model.graph
    weights, casts = [], []
    for tensor in graph.initializer:
        if tensor.data_type == TensorProto.FLOAT and int(np.prod(tensor.dims)) > HALVE_ABOVE:
            values = numpy_helper.to_array(tensor).astype(np.float16)
            half = numpy_helper.from_array(values, tensor.name + "_half")
            weights.append(half)
            casts.append(
                helper.make_node(
                    "Cast",
                    [half.name],
                    [tensor.name],
                    to=TensorProto.FLOAT,
                    name=tensor.name + "_cast",
                )
            )
        else:
            weights.append(tensor)
    nodes = casts + list(graph.node)
    del graph.initializer[:]
    graph.initializer.extend(weights)
    del graph.node[:]
    graph.node.extend(nodes)
    return model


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
    picture = PictureHalf(model).eval()

    path = out / "siglip2_picture_half.onnx"
    torch.onnx.export(
        picture,
        torch.zeros(1, 3, 224, 224),
        str(path),
        input_names=["pixels"],
        output_names=["embedding"],
        opset_version=17,
        dynamo=False,
    )
    onnx.save(halve(onnx.load(str(path))), str(path))
    onnx.checker.check_model(onnx.load(str(path)))

    generator = torch.Generator().manual_seed(0)
    pixels = torch.randn(4, 3, 224, 224, generator=generator)
    with torch.no_grad():
        embedding = picture(pixels)
    (out / "parity").mkdir()
    np.savez(
        out / "parity" / "siglip2_picture.npz",
        **{"in.pixels": pixels.numpy(), "out.embedding": embedding.numpy()},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
