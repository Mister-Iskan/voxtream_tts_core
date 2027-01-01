import re
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

from voxtream.utils.text.normalizer import english_normalizer
from voxtream.utils.text.ru.stress import split_written_stress

_RUSSIAN_ACCENT = re.compile(r"([АЕЁИОУЫЭЮЯаеёиоуыэюя])\u0301")


def normalize_stress(text: str, language: str) -> str:
    return _RUSSIAN_ACCENT.sub(r"+\1", text) if language == "ru" else text


@dataclass
class PreparedWords:
    language: str
    text: str
    output: object
    stress: list[str] | None


class TextLookahead:
    """Keep the language processors sequential and leave tensors on the synthesis thread."""

    def __init__(self, native, pool: ThreadPoolExecutor):
        self.native = native
        self._pool = pool
        self._pending: Future[PreparedWords] | None = None
        self._key = None
        self._prepared: PreparedWords | None = None

    def _prepare(self, language: str, text: str) -> PreparedWords:
        if language == "en-us":
            return PreparedWords(language, text, self.native.phonemize(text, language=language), None)
        output = self.native.g2p(language)(text)
        stress = self.native.russian_stress(output.text, output.words) if language == "ru" else None
        return PreparedWords(language, text, output, stress)

    def schedule(self, language: str, text: str) -> None:
        if language == "ru":
            text = split_written_stress(normalize_stress(text, language))[0]
        elif language == "en":
            language, text = "en-us", english_normalizer(text)
        if self._pending is not None:
            self._pending.cancel()
        self._key = (language, text)
        self._pending = self._pool.submit(self._prepare, language, text)

    def phonemize(self, text: str, *, language: str):
        if self._pending is not None and self._key == (language, text):
            pending, self._pending = self._pending, None
            self._prepared = pending.result()
        prepared = self._prepared
        if prepared is None or (language, text) != (prepared.language, prepared.text):
            prepared = self._pool.submit(self._prepare, language, text).result()
            self._prepared = prepared
        return prepared.output

    def g2p(self, language):
        return lambda text: self.phonemize(text, language=language)

    def russian_stress(self, text, words):
        prepared = self._prepared
        if prepared and prepared.language == "ru" and text == prepared.output.text and words == prepared.output.words:
            return prepared.stress
        return self._pool.submit(self.native.russian_stress, text, words).result()


@contextmanager
def prepare_ahead(ctx, language):
    attribute = "phonemizer" if language == "en" else "frontends"
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="voxtream-text") as pool:
        frontend = TextLookahead(getattr(ctx, attribute), pool)
        setattr(ctx, attribute, frontend)
        try:
            yield lambda text: frontend.schedule(language, text)
        finally:
            setattr(ctx, attribute, frontend.native)
