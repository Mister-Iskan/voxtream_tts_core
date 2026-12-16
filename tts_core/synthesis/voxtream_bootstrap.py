import os
import sys
from importlib import import_module
from shutil import which
from threading import Lock
from typing import TYPE_CHECKING

from .. import const
from . import SynthesisError

if TYPE_CHECKING:
    from .voxtream_backend import VoXtreamBackend


_IMPORT_LOCK = Lock()


def create_voxtream_backend(*, download: bool) -> "VoXtreamBackend":
    with _IMPORT_LOCK:
        backend = _load_backend_module(download)
    return backend.VoXtreamBackend(download=download)


def _load_backend_module(download: bool):
    hf = sys.modules.get("huggingface_hub.constants")
    if hf is not None and hf.HF_HUB_OFFLINE != (not download):
        raise SynthesisError("The Hugging Face mode is already set. Start tts_core in a separate process.")
    _ensure_espeak()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    offline = "0" if download else "1"
    os.environ["HF_HUB_OFFLINE"] = offline
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHAINLP_OFFLINE"] = offline

    bootstrap = import_module(".voxtream_import", package=__package__)
    return bootstrap.import_backend()


def _ensure_espeak() -> None:
    if which("espeak-ng") or which("espeak"):
        return
    if sys.platform == "darwin":
        for directory in const.MACOS_ESPEAK_DIRS:
            if which("espeak-ng", path=directory) or which("espeak", path=directory):
                current_path = os.environ.get("PATH") or os.defpath
                os.environ["PATH"] = os.pathsep.join((current_path, directory))
                return
        raise SynthesisError("VoXtream3 could not find eSpeak NG. Run brew install espeak-ng.")
    raise SynthesisError("VoXtream3 could not find eSpeak NG. Install it and add it to PATH.")
