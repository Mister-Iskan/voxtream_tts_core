import os
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from shutil import which
from threading import Event, Lock, get_ident
from typing import TYPE_CHECKING

from .. import const
from . import SynthesisError

if TYPE_CHECKING:
    from .voxtream_backend import VoXtreamWrapper

_MODEL_LOCK = Lock()


def create_voxtream_wrapper(
    *, voices_dir: Path = const.DEFAULT_VOICES_DIR, download: bool = False, language: str | None = None,
) -> "VoXtreamWrapper":
    with _MODEL_LOCK:
        _configure_environment(download)
        return import_backend().VoXtreamWrapper(voices_dir=voices_dir, download=download, language=language)


def _configure_environment(download: bool) -> None:
    if sys.platform == "win32":
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("KMP_BLOCKTIME", "0")
    hf = sys.modules.get("huggingface_hub.constants")
    if hf is not None and hf.HF_HUB_OFFLINE != (not download):
        raise SynthesisError("The Hugging Face mode is already set. Start tts_core in a separate process.")
    _ensure_espeak()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    offline = "0" if download else "1"
    os.environ["HF_HUB_OFFLINE"] = offline
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHAINLP_OFFLINE"] = offline


def import_backend():
    from unittest.mock import patch

    import nltk

    if "g2p_en.g2p" not in sys.modules:
        original, owner = nltk.download, get_ident()

        def optional_download(resource, *args, **kwargs):
            if get_ident() != owner:
                return original(resource, *args, **kwargs)
            if resource in ("averaged_perceptron_tagger", "cmudict"):
                return False
            raise SynthesisError("Unexpected language resource download.")

        with patch.object(nltk, "download", optional_download):
            import_module("g2p_en")
    return import_module(".voxtream_backend", package=__package__)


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


def prepare_assets(
    *, voices_dir: Path = const.DEFAULT_VOICES_DIR, languages: Sequence[str] | None = None,
) -> tuple[str, ...]:
    requested = tuple(const.LANGUAGES if languages is None else languages)
    engine = create_voxtream_wrapper(voices_dir=voices_dir, download=True)
    for language in requested:
        text = const.LANGUAGES[language]["sample"]
        for _ in engine.iter_pcm(text, language, "male", Event()):
            pass
    return requested
