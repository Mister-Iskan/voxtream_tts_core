"""Validate the JSONL sent by Obsidian and convert it to runtime commands."""

import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from . import const
from .dto.commands import Command, ControlCommand, SkipCommand
from .dto.requests import SpeechRequest


class WireModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", hide_input_in_errors=True)


class SpeakParams(WireModel):
    text: str = Field(max_length=const.MAX_SELECTION)
    language: str
    voice: str = Field(min_length=1, max_length=const.MAX_VOICE_NAME_CHARS)
    cleanup: bool
    audio_mode: Literal["pcm"] = Field(default="pcm", alias="audioMode")
    speaking_rate: float = Field(
        default=const.DEFAULT_SPEAKING_RATE, alias="speakingRate",
        ge=const.MIN_SPEAKING_RATE, le=const.MAX_SPEAKING_RATE, allow_inf_nan=False,
    )

    @field_validator("language")
    @classmethod
    def require_supported_language(cls, language: str) -> str:
        if language not in const.LANGUAGES:
            raise ValueError("Unsupported VoXtream3 language code.")
        return language

    @field_validator("text")
    @classmethod
    def require_nonblank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("The speech text is empty.")
        return text


class RequestMessage(WireModel):
    request_id: str = Field(alias="id", min_length=1, max_length=const.MAX_REQUEST_ID_CHARS)


class SpeakMessage(RequestMessage):
    action: Literal["speak"]
    params: SpeakParams

    def to_command(self) -> SpeechRequest:
        params = self.params
        return SpeechRequest(
            self.request_id, params.text, params.language, params.voice, params.cleanup, params.speaking_rate,
        )


class SkipMessage(RequestMessage):
    action: Literal["skip"]
    group_index: int = Field(alias="sentenceIndex", ge=0, lt=const.MAX_SELECTION)

    def to_command(self) -> SkipCommand:
        return SkipCommand(self.request_id, self.group_index)


class ControlMessage(RequestMessage):
    action: Literal["cancel", "consumed"]

    def to_command(self) -> ControlCommand:
        return ControlCommand(self.action, self.request_id)


_WIRE_COMMAND = TypeAdapter(Annotated[SpeakMessage | SkipMessage | ControlMessage, Field(discriminator="action")])
_FIELD_ERRORS = {
    "id": "Invalid request ID.",
    "language": "Unsupported VoXtream3 language code.",
    "sentenceIndex": "Invalid playback group index.",
    "audioMode": "Only PCM audio is supported.",
    "speakingRate": "Speaking rate must be between 2 and 6 syllables per second.",
}
_INVALID_PARAMS = "Invalid speech parameters."


def parse_command(line: bytes) -> Command:
    message = json.loads(line.decode("utf-8"))
    if not isinstance(message, dict):
        raise TypeError("Expected a JSON object.")
    try:
        return _WIRE_COMMAND.validate_python(message).to_command()
    except ValidationError as error:
        issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
        if issue["type"] in ("union_tag_not_found", "union_tag_invalid"):
            raise ValueError("Unknown command.") from None
        location = issue["loc"]
        if location == ("speak", "params"):
            raise TypeError(_INVALID_PARAMS) from None
        raise ValueError(_FIELD_ERRORS.get(location[-1], _INVALID_PARAMS)) from None
