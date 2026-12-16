from typing import Literal, NamedTuple

from .requests import SpeechRequest


class ControlCommand(NamedTuple):
    action: Literal["cancel", "consumed"]
    request_id: str


class SkipCommand(NamedTuple):
    request_id: str
    group_index: int


Command = SpeechRequest | ControlCommand | SkipCommand
