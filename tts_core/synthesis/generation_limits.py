from copy import copy

from voxtream.utils.generator.text import is_vowel_phone, read_text

from .. import const
from . import SynthesisError


class SplitRequired(SynthesisError):
    """Raised before the first audio frame when an utterance needs subdivision."""


class CheckedFrontend:
    """Preflight each utterance and confirm that the generator reaches its end."""

    def __init__(self, model) -> None:
        self._native = model.frontend
        self._vowels = {idx for phone, idx in model.ctx.vocab.root_to_id.items() if is_vowel_phone(phone)}
        self.reset(1.0)

    def reset(self, speaking_rate: float) -> None:
        self._rate = speaking_rate
        self._reached_text_end = False

    def prepare_non_streaming_text(self, text, prompt_phone_tokens, prompt_len, ctx):
        self._reached_text_end = False
        result = self._native.prepare_non_streaming_text(text, prompt_phone_tokens, prompt_len, ctx)
        tokens = result[0]
        self._check_phone_capacity(text, tokens, prompt_len, ctx)
        self._check_estimated_duration(text, tokens, prompt_len, ctx)
        return result

    @staticmethod
    def _check_phone_capacity(text, tokens, prompt_len, ctx) -> None:
        if tokens.shape[1] < ctx.config.max_phone_tokens:
            return
        text_phone_capacity = ctx.config.max_phone_tokens - prompt_len - 1
        if len(read_text(text, copy(ctx))[0]) > text_phone_capacity:
            raise SplitRequired("The utterance exceeds the phoneme budget.")

    def _check_estimated_duration(self, text, tokens, prompt_len, ctx) -> None:
        if " " not in text and not const.SENTENCE_BOUNDARY_PATTERN.search(text, 0, len(text) - 1):
            return
        roots = tokens[0, prompt_len:-1, 0].tolist()
        syllables = sum(root in self._vowels for root in roots)
        estimated_syllable_capacity = (
            self._rate * ctx.config.max_audio_length_ms / 1000 * const.UTTERANCE_SPEECH_TIME_FRACTION
        )
        if syllables > estimated_syllable_capacity:
            raise SplitRequired("The utterance exceeds the estimated duration limit.")

    def update_indices_and_tokens(self, **kwargs):
        tokens, state = self._native.update_indices_and_tokens(**kwargs)
        config = kwargs["ctx"].config
        current_frame = kwargs["idx"]
        frame_limit = config.max_audio_length_ms // config.mimi_frame_ms
        self._reached_text_end = all((
            state.eos_idx == current_frame,
            kwargs["phone_seq_len"] == kwargs["max_phone_idx"],
            current_frame + 1 < frame_limit,
        ))
        return tokens, state

    def require_end(self) -> None:
        if not self._reached_text_end:
            raise SynthesisError("VoXtream3 reached the duration limit before finishing the utterance.")
