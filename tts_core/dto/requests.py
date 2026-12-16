from typing import NamedTuple

from .. import const


class SpeechRequest(NamedTuple):
    request_id: str
    text: str
    language: str
    voice: str
    cleanup: bool
    speaking_rate: float = const.DEFAULT_SPEAKING_RATE
