import numpy as np
import pytest

from publisher import parity, recipe
from tests.helpers import write_onnx, write_reference

THRESHOLD = recipe.Parity("m.onnx", "r.npz", 0.9999998)
INPUTS = np.array([[1, 2, 3], [3, 2, 1], [0, 1, 0]], dtype=np.float32)


def test_cosine_of_equal_arrays_is_one_and_the_lowest_sample_counts():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert parity.lowest_cosine(a, a) == pytest.approx(1.0)
    assert parity.lowest_cosine(a, np.array([[1.0, 0.0], [1.0, 1.0]])) == pytest.approx(2**-0.5)


def test_a_zero_or_nan_output_is_refused():
    a = np.ones((1, 3))
    with pytest.raises(parity.ParityError):
        parity.lowest_cosine(a, np.zeros((1, 3)))
    with pytest.raises(parity.ParityError):
        parity.lowest_cosine(a, np.full((1, 3), np.nan))


def test_an_identical_model_passes(tmp_path):
    write_onnx(tmp_path / "m.onnx", np.eye(3))
    write_reference(tmp_path / "r.npz", INPUTS, np.eye(3))
    assert parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", THRESHOLD) >= 0.9999998


def test_a_model_that_drifted_fails(tmp_path):
    drifted = np.eye(3) + 0.05 * np.ones((3, 3))
    write_onnx(tmp_path / "m.onnx", drifted)
    write_reference(tmp_path / "r.npz", INPUTS, np.eye(3))
    with pytest.raises(parity.ParityError, match="below the threshold"):
        parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", THRESHOLD)


def test_a_tiny_difference_passes_a_loose_threshold_and_fails_a_tight_one(tmp_path):
    write_onnx(tmp_path / "m.onnx", np.eye(3) + 1e-3)
    write_reference(tmp_path / "r.npz", INPUTS, np.eye(3))
    loose = recipe.Parity("m.onnx", "r.npz", 0.99)
    assert parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", loose) > 0.99
    with pytest.raises(parity.ParityError):
        parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", THRESHOLD)


def test_a_reference_holding_a_pickle_is_not_loaded(tmp_path):
    np.savez(
        tmp_path / "r.npz", **{"in.x": np.array([object()], dtype=object), "out.embedding": INPUTS}
    )
    write_onnx(tmp_path / "m.onnx", np.eye(3))
    with pytest.raises(ValueError, match="pickle"):
        parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", THRESHOLD)


def test_a_file_that_is_not_a_model_is_a_parity_error(tmp_path):
    (tmp_path / "m.onnx").write_bytes(b"not a model")
    write_reference(tmp_path / "r.npz", INPUTS, np.eye(3))
    with pytest.raises(parity.ParityError, match="could not run"):
        parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", THRESHOLD)


def test_a_graph_for_a_batch_of_one_is_checked_sample_by_sample(tmp_path):
    write_onnx(tmp_path / "m.onnx", np.eye(3), batch=1)
    write_reference(tmp_path / "r.npz", INPUTS, np.eye(3))
    assert parity.check(tmp_path / "m.onnx", tmp_path / "r.npz", THRESHOLD) >= 0.9999998
