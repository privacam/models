"""The parity check: a converted file must answer like the original, in onnxruntime."""

from pathlib import Path

import numpy as np
import onnxruntime

from publisher.recipe import Parity


class ParityError(Exception):
    """A converted model that does not match its reference, or a reference that is unusable."""


def lowest_cosine(expected: np.ndarray, actual: np.ndarray) -> float:
    """The lowest cosine between matching samples (the first axis), in float64."""
    if expected.shape != actual.shape:
        raise ParityError(f"shape {actual.shape} differs from the reference {expected.shape}")
    a = expected.reshape(len(expected), -1).astype(np.float64)
    b = actual.reshape(len(actual), -1).astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if not np.all(np.isfinite(b)) or np.any(norms == 0):
        raise ParityError("an output is not finite or has no length")
    return float(np.min(np.sum(a * b, axis=1) / norms))


def _arrays(reference: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    # allow_pickle is off: the file was written by the sandboxed, untrusted step.
    with np.load(reference, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    inputs = {k[3:]: v for k, v in arrays.items() if k.startswith("in.")}
    outputs = {k[4:]: v for k, v in arrays.items() if k.startswith("out.")}
    if not inputs or not outputs:
        raise ParityError("the reference needs in.<name> and out.<name> arrays")
    return inputs, outputs


def check(model: Path, reference: Path, check_: Parity) -> float:
    """Run `model` on the reference inputs and compare; returns the lowest cosine.

    Raises ParityError when it is below the threshold.
    """
    inputs, outputs = _arrays(reference)
    try:
        session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        names = [o.name for o in session.get_outputs()]
        # One sample at a time: a published graph takes a batch of exactly one.
        samples = len(next(iter(inputs.values())))
        runs = [
            session.run(names, {name: value[i : i + 1] for name, value in inputs.items()})
            for i in range(samples)
        ]
        actual = {name: np.concatenate([run[n] for run in runs]) for n, name in enumerate(names)}
    # onnxruntime's errors share no base class but Exception.
    except Exception as error:
        # The class name only: its message holds a path.
        raise ParityError(
            f"onnxruntime could not run {model.name}: {type(error).__name__}"
        ) from error
    if set(names) != set(outputs):
        raise ParityError("the model's outputs differ from the reference's")
    lowest = min(lowest_cosine(outputs[name], actual[name]) for name in names)
    if lowest < check_.threshold:
        raise ParityError(
            f"{model.name}: lowest cosine {lowest:.9f} is below the threshold {check_.threshold}"
        )
    return lowest
