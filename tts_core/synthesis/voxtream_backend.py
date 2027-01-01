import json
import logging
import os
import sys
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy
from functools import partial
from importlib.resources import files
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import certifi
import numpy as np
import soundfile
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
from torch import Tensor, jit, set_num_threads
from voxtream import generator
from voxtream.config import SpeechGeneratorConfig
from voxtream.resources import resource_path
from voxtream.utils import model
from voxtream.utils.generator import setup
from voxtream.utils.generator.helpers import configure_cpu_threads
from voxtream.utils.generator.text import LanguageFrontends
from voxtream.utils.text.ru import stress

from .. import const
from . import SynthesisError
from .assets import ModelAssets
from .chunker import split_model_utterance
from .cpu import CpuTuner, Profile, cpu_profile
from .generation_limits import CheckedFrontend, SplitRequired
from .lookahead import normalize_stress, prepare_ahead
from .prompt_cache import cached_prompt
from .speaker_encoder import load_speaker_encoder
from .voice_sample import VoiceSample, matches_unindexed_mp3


def _load_silero_vad():
    with files("silero_vad.data").joinpath("silero_vad.jit").open("rb") as stream:
        return jit.load(stream, map_location="cpu").eval()


def _load_unicode_stress(frontends: LanguageFrontends) -> None:
    import pycrfsuite

    class MemoryTagger(pycrfsuite.Tagger):
        def open(self, name):
            self._model_bytes = Path(name).read_bytes()
            return self.open_inmemory(self._model_bytes)

    with patch.object(pycrfsuite, "Tagger", MemoryTagger):
        frontends.russian_stress("", [])


class VoXtreamWrapper:
    """Owns the VoXtream3 model and adapts its audio output."""

    def __init__(
        self, *, voices_dir: Path = const.DEFAULT_VOICES_DIR, download: bool = False, language: str | None = None,
    ) -> None:
        self._voices_dir = voices_dir.expanduser().absolute()
        self._prompt_key = None
        self._prompt_encoding = None
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        self._download = download
        self._assets = ModelAssets(download=download)
        cores = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        self._threads, self._accent_threads = cpu_profile(sys.platform, cores)
        self._russian_assets_ready = False
        if language == "ru" and not download:
            with ThreadPoolExecutor(max_workers=1) as pool:
                russian = pool.submit(self._load_russian_frontends)
                self._generator = self._create_generator()
                self._generator.ctx.frontends = russian.result()
        else:
            self._generator = self._create_generator()
        self._cpu = CpuTuner(self._threads, cores, self._apply_profile,
                             enabled=not download and sys.platform in ("win32", "darwin") and bool(self._generator.gguf))
        self._limits = CheckedFrontend(self._generator)
        self._generator.frontend = self._limits
        self._voices = {
            "male": resource_path("assets/audio/english_male.flac"),
            "female": resource_path("assets/audio/english_female.flac"),
        }

    def _apply_profile(self, profile: Profile) -> None:
        model = self._generator.model
        set_num_threads(profile.torch)
        for stack in (model.temp_former, model.dep_former, model.mog_head.mlp, self._generator.mimi.decoder_transformer):
            stack.set_threads(profile.llama)

    def _load_russian_frontends(self, current: LanguageFrontends | None = None) -> LanguageFrontends:
        try:
            snapshot = self._assets.folder(stress.REPO)
        except LocalEntryNotFoundError:
            raise self._missing_language_resources("ru") from None
        folder = stress.koziev_folder(snapshot)
        self._assets.verify_accent_copy(stress.REPO, folder)
        frontends = copy(current) if current is not None else LanguageFrontends(logging.getLogger("voxtream"))
        with patch.object(stress, "load", partial(stress.load, threads=self._accent_threads)):
            if str(folder).isascii():
                frontends.russian_stress("", [])
            else:
                _load_unicode_stress(frontends)
        self._russian_assets_ready = True
        return frontends

    def _create_generator(self) -> generator.SpeechGenerator:
        deferred = not self._download and bool(os.getenv("VOXTREAM_PROMPT_CACHE"))

        def load_codec(**options):
            if deferred and "gguf" not in options:
                return None
            return setup.load_mimi_model(**options)

        def create_speaker_encoder(**options):
            if not deferred:
                return load_speaker_encoder(**options, download=self._download)

        transformer_with_placeholder_vocab = partial(model.get_llama3_2, vocab_size=1)
        config_path = resource_path("configs/generator.json")
        config = SpeechGeneratorConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        config.cpu_threads = self._threads
        rates = json.loads(resource_path("configs/speaking_rate.json").read_text(encoding="utf-8"))

        try:
            config.model_repo = str(self._assets.folder(config.model_repo))
            with (
                patch.object(model, "get_llama3_2", transformer_with_placeholder_vocab),
                patch.object(generator, "load_mimi_model", load_codec),
                patch.object(generator, "load_speaker_encoder", create_speaker_encoder),
                patch.object(generator, "load_silero_vad", _load_silero_vad),
                patch.object(setup, "hf_hub_download", self._assets.model_file),
            ):
                configure_cpu_threads(config.cpu_threads, inter_op_threads=1)
                return generator.SpeechGenerator(config, rates)
        except LocalEntryNotFoundError:
            raise SynthesisError("VoXtream3 weights are missing. Run python -m tts_core --prepare.") from None

    @property
    def sample_rate(self) -> int:
        return self._generator.config.mimi_sr

    def _prompt(self, voice: str):
        path = self._voices.get(voice)
        if path is not None:
            if self._prompt_key != path:
                self._prompt_encoding = cached_prompt(path.read_bytes(), lambda: self.encode_prompt(path))
                self._prompt_key = path
            return path, self._prompt_encoding

        sample = VoiceSample(self._voices_dir, voice)
        with sample.open() as (fingerprint, source):
            if self._prompt_key != fingerprint:
                data = sample.read_verified(source, fingerprint)
                self._prompt_encoding = cached_prompt(data, lambda: self._encode_custom_prompt(data))
                self._prompt_key = fingerprint
        return sample.path, self._prompt_encoding

    def _encode_custom_prompt(self, data: bytes):
        with TemporaryDirectory(prefix="tts-voice-") as directory:
            snapshot = Path(directory) / "sample.mp3"
            snapshot.write_bytes(data)
            self.validate_mp3(snapshot)
            return self.encode_prompt(snapshot)

    def prepare_groups(self, language: str):
        self._ensure_language_resources(language)
        return prepare_ahead(self._generator.ctx, language)

    def iter_pcm(
        self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float = const.DEFAULT_SPEAKING_RATE
    ) -> Generator[bytes, None, None]:
        if cancel.is_set():
            return
        path, encoding = self._prompt(voice)
        if cancel.is_set():
            return
        text = normalize_stress(text, language)
        self._ensure_language_resources(language)
        pending_utterances = [text]
        while pending_utterances and not cancel.is_set():
            utterance = pending_utterances.pop()
            try:
                yield from self._synthesize_utterance(path, encoding, utterance, language, cancel, speaking_rate)
            except SplitRequired:
                left, right = split_model_utterance(utterance)
                pending_utterances.extend((right, left))

    def _ensure_language_resources(self, language: str) -> None:
        if language == "ru" and not self._russian_assets_ready:
            context = self._generator.ctx
            context.frontends = self._load_russian_frontends(context.frontends)

        if language == "ar" and not self._download:
            model_dir = files("catt_tashkeel").joinpath("onnx_models", "eo_model")
            if not all(model_dir.joinpath(name).is_file() for name in ("encoder.onnx", "decoder.onnx")):
                raise self._missing_language_resources(language)

    def encode_prompt(self, path: Path) -> tuple[Tensor, Tensor]:
        try:
            ctx = self._generator.ctx
            if ctx.mimi_prompt is None:
                with patch.object(setup, "hf_hub_download", self._assets.model_file):
                    ctx.mimi_prompt = setup.load_mimi_model(
                        ctx.config, ctx.device, ctx.dtype, ctx.config.num_codebooks,
                    )
            if ctx.spk_enc is None:
                ctx.spk_enc = load_speaker_encoder(ctx.config, ctx.device, ctx.dtype, download=self._download)
            return self._generator.encode_prompt(path)
        except (OSError, RuntimeError, ValueError, AssertionError):
            raise SynthesisError("Could not encode the voice sample.") from None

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
                for frame, _ in self._cpu.frames(stream, cancel):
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
                if (
                    sample.format == "MP3"
                    and sample.subtype == "MPEG_LAYER_III"
                    and sample.channels in (1, 2)
                    and 0 < sample_rate <= const.MAX_VOICE_SAMPLE_RATE
                ):
                    decoded = len(sample.read(max_frames + 1, dtype="int16"))
                    if min_frames <= decoded <= max_frames and (
                        decoded == sample.frames or matches_unindexed_mp3(path.read_bytes(), sample_rate, decoded)
                    ):
                        return
        except (OSError, RuntimeError):
            raise SynthesisError("Could not open the MP3 voice sample.") from None
        raise SynthesisError("A custom voice needs a complete MP3 with 3 to 20 seconds of clean speech.")
