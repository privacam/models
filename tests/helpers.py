"""Tiny fixtures: a fake ONNX model, recipe files and fake tools."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from publisher import manifest, recipe, release


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_onnx(path: Path, weights: np.ndarray, batch: int | None = None) -> None:
    """A model that multiplies its 2-D float input `x` by `weights` (a 3x3 matrix)."""
    node = helper.make_node("MatMul", ["x", "w"], ["embedding"])
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, 3])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [batch, 3])],
        [numpy_helper.from_array(weights.astype(np.float32), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, str(path))


def write_reference(path: Path, inputs: np.ndarray, weights: np.ndarray) -> None:
    np.savez(path, **{"in.x": inputs, "out.embedding": inputs @ weights})


def write_recipe(root: Path, model_id: str, body: str, convert: bool = False) -> None:
    directory = root / "recipes" / model_id
    directory.mkdir(parents=True)
    (directory / "recipe.toml").write_text(f'id = "{model_id}"\n{body}', encoding="utf-8")
    (directory / "LICENSE.txt").write_text("a license\n", encoding="utf-8")
    if convert:
        (directory / "convert.py").write_text("# fake\n", encoding="utf-8")


PAYLOAD = b"fake model bytes"


def as_downloaded_body(confirmed: bool = True, sha256: str | None = None) -> str:
    return f"""kind = "as-downloaded"
license = "Apache-2.0"
license_confirmed = {str(confirmed).lower()}

[[source]]
name = "m.onnx"
url = "https://example.invalid/m.onnx"
bytes = 1000
sha256 = "{sha256 or sha(PAYLOAD)}"
"""


def converted_body(threshold: float = 0.9999998) -> str:
    return f"""kind = "converted"
license = "Apache-2.0"
license_confirmed = true

[[source]]
name = "in.bin"
url = "https://example.invalid/in.bin"
bytes = 1000
sha256 = "{sha(PAYLOAD)}"

[[output]]
name = "m.onnx"

[[parity]]
file = "m.onnx"
reference = "parity/m.npz"
threshold = {threshold}
"""


class Fakes:
    """Fake tools that record what they were asked to do."""

    def __init__(
        self,
        answer: bool = True,
        payload: bytes = PAYLOAD,
        dirty: bool = False,
        releases: dict[str, str] | None = None,
    ):
        self.answer = answer
        self.payload = payload
        self.dirty = dirty
        self.releases = releases or {}  # tag -> the text of its manifest
        self.drafts: tuple[str, ...] = ()
        self.fetched: list[str] = []
        self.commands: list[list[str]] = []
        self.environments: list[dict | None] = []
        self.said: list[str] = []
        self.questions: list[str] = []
        self.convert_weights = np.eye(3)
        self.symlink_output = False

    def fetch(self, url: str, destination: Path, max_bytes: int) -> None:
        self.fetched.append(url)
        destination.write_bytes(self.payload)

    def run(self, command: list[str], **kwargs) -> subprocess.CompletedProcess:
        self.commands.append(command)
        self.environments.append(kwargs.get("env"))
        if command[0] == "/usr/bin/sandbox-exec":
            self.conversion_cwd = kwargs.get("cwd")
        if command[:3] == ["gh", "release", "list"]:
            drafts = () if "--exclude-drafts" in command else self.drafts
            tags = "\n".join([*self.releases, *drafts])
            return subprocess.CompletedProcess(command, 0, stdout=tags)
        if command[:3] == ["gh", "release", "download"]:
            return subprocess.CompletedProcess(command, 0, stdout=self.releases[command[3]])
        if command[0] == "/usr/bin/sandbox-exec":
            out = Path(command[-1])
            if self.symlink_output:
                (out / "m.onnx").symlink_to("/etc/hosts")
            else:
                write_onnx(out / "m.onnx", self.convert_weights)
            (out / "parity").mkdir()
            write_reference(out / "parity" / "m.npz", np.eye(3, dtype=np.float32), np.eye(3))
        return subprocess.CompletedProcess(command, 0)

    def ask(self, question: str) -> bool:
        self.questions.append(question)
        return self.answer

    def git(self, arguments: list[str]) -> str:
        if arguments[0] == "status":
            return " M recipes\n" if self.dirty else ""
        return "0123456789abcdef0123456789abcdef01234567\n"

    def tools(self, platform: str = "darwin") -> release.Tools:
        return release.Tools(self.fetch, self.run, self.ask, self.said.append, self.git, platform)

    def gh_calls(self) -> list[list[str]]:
        """The `gh release create` calls: what would leave the Mac."""
        return [c for c in self.commands if c[:3] == ["gh", "release", "create"]]

    def inputs_manifest(self, root: Path, model_id: str) -> str:
        """The manifest text of a release made from the recipe now in `root`."""
        spec = recipe.load(root / "recipes", model_id)
        return f'inputs_sha256 = "{manifest.inputs_sha256(spec)}"\n'
