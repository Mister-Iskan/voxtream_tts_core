import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from . import SynthesisError


class ModelAssets:
    """Resolve immutable snapshots and verify the bytes consumed by the CPU backend."""

    def __init__(self, *, download: bool) -> None:
        self._download = download
        self._specs = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf-8"))
        self._folders: dict[str, Path] = {}

    @staticmethod
    def _verify(file: Path, digest: str) -> None:
        try:
            with file.open("rb") as source:
                valid = hashlib.file_digest(source, "sha256").hexdigest() == digest
        except OSError:
            valid = False
        if not valid:
            raise SynthesisError("A model file is missing or corrupt. Check the cache and run --prepare.")

    def folder(self, repo: str) -> Path:
        folder = self._folders.get(repo)
        if folder is not None:
            return folder

        spec = self._specs[repo]
        folder = Path(snapshot_download(
            repo, revision=spec["revision"], local_files_only=not self._download,
            allow_patterns=list(spec["files"]), token=False,
        ))
        for name, digest in spec["files"].items():
            file = folder / name
            if self._download and not file.is_file():
                hf_hub_download(repo, name, revision=spec["revision"], token=False)
            self._verify(file, digest)
        self._folders[repo] = folder
        return folder

    def model_file(self, repo: str, filename: str) -> str:
        if filename not in self._specs[repo]["files"]:
            raise SynthesisError("The file is missing from the model manifest.")
        return str(self.folder(repo) / filename)

    def verify_accent_copy(self, repo: str, folder: Path) -> None:
        files = self._specs[repo]["files"]
        for name, digest in files.items():
            if name.startswith("koziev/"):
                self._verify(folder / name, digest)
        if any(path.relative_to(folder).as_posix() not in files for path in (folder / "koziev").rglob("*.py")):
            raise SynthesisError("The RUAccent directory contains an unexpected module.")
