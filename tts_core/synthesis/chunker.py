from .. import const
from . import SynthesisError


def playback_groups(text: str, *, quick_start: bool = False) -> list[str]:
    """Split text into groups that can be sent to the audio player."""
    groups: list[str] = []
    remaining = text
    if quick_start and len(text) > const.PLAYBACK_GROUP_MAX_CHARS:
        ends = [match.end() for match in const.SENTENCE_BOUNDARY_PATTERN.finditer(text, 0, 241)
                if 80 <= match.end() <= 240]
        if ends:
            groups.append(text[:ends[-1]].rstrip())
            remaining = text[ends[-1]:].lstrip()
    while len(remaining) > const.PLAYBACK_GROUP_MAX_CHARS:
        end = _playback_breakpoint(remaining)
        groups.append(remaining[:end].rstrip())
        remaining = remaining[end:].lstrip()
    if remaining:
        groups.append(remaining)
    return groups


def split_model_utterance(text: str) -> tuple[str, str]:
    text = text.strip()
    middle = len(text) // 2
    margin = max(1, len(text) // 4)
    ends = (match.end() for match in const.SENTENCE_BOUNDARY_PATTERN.finditer(text))
    punctuation = (end for end in ends if margin <= end <= len(text) - margin)

    def distance(index: int) -> int:
        return abs(index - middle)

    boundary = min(punctuation, key=distance, default=None)
    if boundary is None:
        spaces = (index for index, char in enumerate(text) if char.isspace())
        boundary = min(spaces, key=distance, default=None)
    if boundary is None:
        raise SynthesisError("A word exceeds the phoneme budget.")
    return text[:boundary].rstrip(), text[boundary:].lstrip()


def _playback_breakpoint(text: str) -> int:
    limit = const.PLAYBACK_GROUP_MAX_CHARS
    minimum = limit // 2
    matches = const.SENTENCE_BOUNDARY_PATTERN.finditer(text, 0, limit + 1)
    ends = (match.end() for match in matches)
    punctuation = max((end for end in ends if minimum <= end <= limit), default=0)
    if punctuation:
        return punctuation
    space = text.rfind(" ", 0, limit + 1)
    return space if space > 0 else limit
