import os
from collections.abc import Iterator
from contextlib import closing
from importlib.resources import files
from itertools import repeat
from pathlib import Path
from threading import Event

import certifi
import numpy as np
import soundfile
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
from torch import Tensor
from voxtream.resources import resource_path
from voxtream.utils.text.ru import stress

from .. import const
from . import SynthesisError
from .assets import ModelAssets
from .chunker import TextChunker
from .generation_limits import CheckedFrontend, SplitRequired
from .speaker_encoder import SpeakerEncoderFactory
from .voxtream_generator import VoXtreamGeneratorFactory


class VoXtreamBackend:
    """Owns the VoXtream3 model and adapts its audio output."""

    def __init__(self, *, download: bool) -> None:
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        self._download = download
        self._assets = ModelAssets(download=download)
        self._russian_assets_ready = False
        speaker_encoders = SpeakerEncoderFactory(download=download)
        try:
            self._generator = VoXtreamGeneratorFactory(speaker_encoders.create).create(self._assets)
        except LocalEntryNotFoundError:
            raise SynthesisError("Local model weights are missing. Run python -m tts_core --prepare.") from None
        self._limits = CheckedFrontend(self._generator)
        self._generator.frontend = self._limits
        self.voices = {
            "male": resource_path("assets/audio/english_male.flac"),
            "female": resource_path("assets/audio/english_female.flac"),
        }

    @property
    def sample_rate(self) -> int:
        return self._generator.config.mimi_sr

    def encode_prompt(self, path: Path) -> tuple[Tensor, Tensor]:
        try:
            return self._generator.encode_prompt(path)
        except (OSError, RuntimeError, ValueError, AssertionError):
            raise SynthesisError("Could not encode the voice sample.") from None

    def generate_pcm(
        self,
        path: Path,
        encoding: tuple[Tensor, Tensor],
        text: str,
        language: str,
        cancel: Event,
        *,
        speaking_rate: float,
    ) -> Iterator[bytes]:
        self._ensure_language_resources(language)
        pending_utterances = [text]
        while pending_utterances and not cancel.is_set():
            utterance = pending_utterances.pop()
            try:
                yield from self._synthesize_utterance(path, encoding, utterance, language, cancel, speaking_rate)
            except SplitRequired:
                left, right = TextChunker.split_model_utterance(utterance)
                pending_utterances.extend((right, left))

    def _ensure_language_resources(self, language: str) -> None:
        if language == "ru" and not self._russian_assets_ready:
            try:
                snapshot = self._assets.folder(stress.REPO)
            except LocalEntryNotFoundError:
                raise self._missing_language_resources(language) from None
            self._assets.verify_accent_copy(stress.REPO, stress.koziev_folder(snapshot))
            self._russian_assets_ready = True

        if language == "ar" and not self._download:
            model_dir = files("catt_tashkeel").joinpath("onnx_models", "eo_model")
            if not all(model_dir.joinpath(name).is_file() for name in ("encoder.onnx", "decoder.onnx")):
                raise self._missing_language_resources(language)

    def _synthesize_utterance(
        self, path: Path, encoding: tuple[Tensor, Tensor], utterance: str, language: str,
        cancel: Event, speaking_rate: float,
    ) -> Iterator[bytes]:
        self._limits.reset(speaking_rate)
        produced_audio = False
        try:
            with closing(self._generator.generate_stream(
                prompt_audio_path=path, prompt_encoding=encoding, text=utterance,
                language=language, speaking_rate=repeat(speaking_rate),
            )) as stream:
                for frame, _ in stream:
                    if cancel.is_set():
                        return
                    if frame.size:
                        produced_audio = True
                        yield (np.clip(frame, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        except OSError as error:
            if isinstance(error, (FileNotFoundError, OfflineModeIsEnabled)) or isinstance(
                error.__cause__, LocalEntryNotFoundError,
            ):
                raise self._missing_language_resources(language) from None
            raise

        if not cancel.is_set():
            self._limits.require_end()
            if not produced_audio:
                raise SynthesisError("VoXtream3 produced no audio for the utterance.")

    @staticmethod
    def _missing_language_resources(language: str) -> SynthesisError:
        return SynthesisError(f"Missing language resources. Run python -m tts_core --prepare --language {language}.")

    @staticmethod
    def validate_mp3(path: Path) -> None:
        try:
            with soundfile.SoundFile(path) as sample:
                sample_rate = sample.samplerate
                min_frames = const.MIN_VOICE_SAMPLE_SECONDS * sample_rate
                max_frames = const.MAX_VOICE_SAMPLE_SECONDS * sample_rate
                if all((
                    sample.format == "MP3",
                    sample.subtype == "MPEG_LAYER_III",
                    sample.channels in (1, 2),
                    0 < sample_rate <= const.MAX_VOICE_SAMPLE_RATE,
                    min_frames <= sample.frames <= max_frames,
                )):
                    return
        except (OSError, RuntimeError):
            raise SynthesisError("Could not open the MP3 voice sample.") from None
        raise SynthesisError("A custom voice needs an MP3 with 3 to 20 seconds of clean speech.")
