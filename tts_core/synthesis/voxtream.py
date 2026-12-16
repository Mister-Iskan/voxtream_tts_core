from collections.abc import Iterator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from .. import const
from .voice_sample import VoiceSample
from .voxtream_bootstrap import create_voxtream_backend


def _normalize_written_stress(text: str, language: str) -> str:
    if language == "ru":
        return const.RUSSIAN_ACCENT_PATTERN.sub(r"+\1", text)
    return text


class VoXtreamEngine:
    def __init__(self, *, voices_dir: Path = const.DEFAULT_VOICES_DIR, download: bool = False) -> None:
        self._backend = create_voxtream_backend(download=download)
        self._voices_dir = voices_dir.expanduser().absolute()
        self._prompt_key = None
        self._prompt_encoding = None

    def _prompt(self, voice: str):
        path = self._backend.voices.get(voice)
        if path is not None:
            if self._prompt_key != path:
                self._prompt_encoding = self._backend.encode_prompt(path)
                self._prompt_key = path
            return path, self._prompt_encoding

        sample = VoiceSample(self._voices_dir, voice)
        with sample.open() as (fingerprint, source):
            if self._prompt_key != fingerprint:
                data = sample.read_verified(source, fingerprint)
                self._prompt_encoding = self._encode_custom_prompt(data)
                self._prompt_key = fingerprint
        return sample.path, self._prompt_encoding

    def _encode_custom_prompt(self, data: bytes):
        with TemporaryDirectory(prefix="tts-voice-") as directory:
            snapshot = Path(directory) / "sample.mp3"
            snapshot.write_bytes(data)
            self._backend.validate_mp3(snapshot)
            return self._backend.encode_prompt(snapshot)

    @property
    def sample_rate(self) -> int:
        return self._backend.sample_rate

    def iter_pcm(
        self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float = const.DEFAULT_SPEAKING_RATE
    ) -> Iterator[bytes]:
        if cancel.is_set():
            return
        path, encoding = self._prompt(voice)
        if cancel.is_set():
            return
        prepared_text = _normalize_written_stress(text, language)
        yield from self._backend.generate_pcm(
            path, encoding, prepared_text, language, cancel, speaking_rate=speaking_rate,
        )


def prepare_assets(
    *, voices_dir: Path = const.DEFAULT_VOICES_DIR, languages: Sequence[str] | None = None,
) -> tuple[str, ...]:
    requested = tuple(const.LANGUAGES if languages is None else languages)
    samples = [(language, const.LANGUAGES[language]["sample"]) for language in requested]
    engine = VoXtreamEngine(voices_dir=voices_dir, download=True)
    for language, text in samples:
        for _ in engine.iter_pcm(text, language, "male", Event()):
            pass
    return requested
