from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from . import const

if TYPE_CHECKING:
    from .runtime import VoXtreamAPI

_CONFIG = ConfigDict(strict=True, frozen=True, hide_input_in_errors=True)


class Command(BaseModel, ABC):
    model_config = _CONFIG

    request_id: str = Field(alias="id", min_length=1, max_length=const.MAX_REQUEST_ID_CHARS)

    @abstractmethod
    def execute(self, api: "VoXtreamAPI") -> None: ...


class SpeakParams(BaseModel):
    model_config = _CONFIG

    text: str = Field(max_length=const.MAX_SELECTION, pattern=r"\S")
    voice: str = Field(min_length=1, max_length=const.MAX_VOICE_NAME_CHARS)
    cleanup: bool
    audio_mode: Literal["pcm"] = Field(default="pcm", alias="audioMode")
    stream_version: int = Field(default=1, alias="streamVersion", ge=1, le=2)
    language: str
    speaking_rate: float = Field(
        default=const.DEFAULT_SPEAKING_RATE, alias="speakingRate",
        ge=const.MIN_SPEAKING_RATE, le=const.MAX_SPEAKING_RATE,
    )

    @field_validator("language")
    @classmethod
    def supported_language(cls, language: str) -> str:
        if language not in const.LANGUAGES:
            raise ValueError("Unsupported VoXtream3 language code.")
        return language


class SpeakCommand(Command):
    action: Literal["speak"] = "speak"
    params: SpeakParams

    def execute(self, api: "VoXtreamAPI") -> None:
        api.speak(self.request_id, self.params)


class CancelCommand(Command):
    action: Literal["cancel"] = "cancel"

    def execute(self, api: "VoXtreamAPI") -> None:
        api.cancel(self.request_id)


class SkipCommand(Command):
    action: Literal["skip"] = "skip"
    group_index: int = Field(alias="sentenceIndex", ge=0, lt=const.MAX_SELECTION)

    def execute(self, api: "VoXtreamAPI") -> None:
        api.skip(self.request_id, self.group_index)


class ConsumedCommand(Command):
    action: Literal["consumed"] = "consumed"

    def execute(self, api: "VoXtreamAPI") -> None:
        api.consumed(self.request_id)


COMMAND_ADAPTER = TypeAdapter(Annotated[
    SpeakCommand | CancelCommand | SkipCommand | ConsumedCommand, Field(discriminator="action"),
])
