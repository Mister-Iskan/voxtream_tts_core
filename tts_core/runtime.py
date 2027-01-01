import logging
from collections.abc import Callable
from contextlib import ExitStack, closing
from pathlib import Path
from threading import Condition, Event, Thread
from typing import TYPE_CHECKING

from . import const
from .audio import audio_event, pcm_packets
from .bridge import CommandQueue
from .cleanup import prepare_text_for_tts
from .protocol import SpeakParams
from .session import SpeechSession
from .synthesis import SynthesisError
from .synthesis.chunker import playback_groups
from .synthesis.voxtream_bootstrap import create_voxtream_wrapper

if TYPE_CHECKING:
    from .synthesis.voxtream_backend import VoXtreamWrapper

logger = logging.getLogger(__name__)


class EventDeliveryError(RuntimeError):
    """The host callback failed. The current request is no longer deliverable."""


class VoXtreamAPI:
    """Own synthesis sessions and serialize access to a single lazy model."""

    def __init__(
        self,
        emit: Callable[[dict[str, object]], None],
        engine_factory: Callable[[], "VoXtreamWrapper"] | None = None,
        *,
        voices_dir: Path = const.DEFAULT_VOICES_DIR,
    ) -> None:
        self._receiver = emit
        self._engine_factory = engine_factory
        self._voices_dir = voices_dir
        self._engine = None
        self._condition = Condition()
        self._session: SpeechSession | None = None
        self._closed = False
        self._worker = Thread(target=self._serve, name="voxtream-synthesis", daemon=True)
        self._worker.start()

    def _emit(self, event: dict[str, object]) -> None:
        try:
            self._receiver(event)
        except Exception as error:
            logger.warning("Event delivery failed (%s)", type(error).__name__)
            raise EventDeliveryError from None

    def report_error(self, request_id: str, error: Exception) -> None:
        name = type(error).__name__
        logger.error("Speech request failed (%s)", name)
        message = str(error) if isinstance(error, SynthesisError) else f"VoXtream3 request failed ({name})."
        self._emit({"id": request_id, "event": "error", "error": message})

    def speak(self, request_id: str, params: SpeakParams) -> None:
        with self._condition:
            if self._closed or not self._worker.is_alive():
                raise RuntimeError("The synthesis runtime has stopped.")
            self._replace_session(SpeechSession(request_id, params))

    def _replace_session(self, session: SpeechSession | None) -> None:
        if self._session is not None:
            self._session.stop()
        self._session = session
        self._condition.notify()

    def _matching_session(self, request_id: str) -> SpeechSession | None:
        session = self._session
        return session if session and session.request_id == request_id else None

    def cancel(self, request_id: str) -> None:
        with self._condition:
            if self._matching_session(request_id):
                self._replace_session(None)

    def skip(self, request_id: str, sentence_index: int) -> None:
        with self._condition:
            if session := self._matching_session(request_id):
                session.skip(sentence_index)

    def consumed(self, request_id: str) -> None:
        with self._condition:
            if session := self._matching_session(request_id):
                session.acknowledge_audio()

    def close(self, timeout: float = 1.0) -> bool:
        with self._condition:
            self._closed = True
            self._replace_session(None)
        self._worker.join(timeout=timeout)
        return not self._worker.is_alive()

    def _serve(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._session is not None or self._closed)
                session = self._session
                if session is None:
                    return
            try:
                self._synthesize(session)
            except EventDeliveryError:
                session.stop()
            finally:
                with self._condition:
                    if self._session is session:
                        self._session = None

    @staticmethod
    def prepare_playback_groups(params: SpeakParams) -> list[str]:
        text = prepare_text_for_tts(params.text) if params.cleanup else " ".join(params.text.split())
        return playback_groups(text, quick_start=params.stream_version == 2)

    def _synthesize(self, session: SpeechSession) -> None:
        try:
            if session.cancelled.is_set():
                return
            groups = self.prepare_playback_groups(session.params)
            if not groups:
                raise SynthesisError("The text is empty after cleanup.")
            if session.cancelled.is_set():
                return

            self._emit({"id": session.request_id, "event": "started", "totalSentences": len(groups)})
            with ExitStack() as cleanup:
                self._stream_groups(session, groups, cleanup)
        except EventDeliveryError:
            raise
        except Exception as error:
            if not session.cancelled.is_set():
                self.report_error(session.request_id, error)
        else:
            if not session.cancelled.is_set():
                self._emit({"id": session.request_id, "event": "completed"})

    def _stream_groups(self, session: SpeechSession, groups: list[str], cleanup: ExitStack) -> None:
        sender = None
        prepare = None
        ready = False
        success = False
        try:
            for index, text in enumerate(groups):
                if session.cancelled.is_set():
                    return
                cancelled = session.begin_group(index)
                if cancelled is None:
                    continue
                if not ready:
                    self._load_engine(session.params.language)
                    if session.cancelled.is_set():
                        return
                    ready = True
                    if session.params.stream_version == 2:
                        self._emit({"id": session.request_id, "event": "ready", "streamVersion": 2,
                                    "windowPackets": session.capacity})
                        sender = Thread(target=self._deliver, args=(session, self._engine.sample_rate),
                                        name="voxtream-pcm", daemon=True)
                        sender.start()
                        if len(groups) > 1 and hasattr(self._engine, "prepare_groups"):
                            prepare = cleanup.enter_context(self._engine.prepare_groups(session.params.language))
                following = groups[index + 1] if index + 1 < len(groups) else None
                self._send_group_audio(session, index, text, cancelled, prepare, following)
            success = True
        finally:
            if sender is not None:
                session.finish(discard=not success)
                sender.join()

    def _deliver(self, session: SpeechSession, sample_rate: int) -> None:
        try:
            while item := session.next_packet():
                index, packet = item
                self._emit(audio_event(session.request_id, index, sample_rate, packet))
        except EventDeliveryError:
            session.stop()

    def _load_engine(self, language: str) -> None:
        if self._engine is None:
            if self._engine_factory is None:
                self._engine = create_voxtream_wrapper(voices_dir=self._voices_dir, language=language)
            else:
                self._engine = self._engine_factory()

    def _send_group_audio(self, session: SpeechSession, group_index: int, text: str, cancelled: Event,
                          prepare: Callable[[str], None] | None, following: str | None) -> None:
        params = session.params
        if cancelled.is_set():
            return
        sample_rate = self._engine.sample_rate
        frames = self._engine.iter_pcm(text, params.language, params.voice, cancelled, speaking_rate=params.speaking_rate)
        with closing(frames):
            for packet in pcm_packets(frames, sample_rate, fast_start=group_index == 0, uniform=params.stream_version == 2):
                if params.stream_version == 2:
                    if not session.enqueue(group_index, packet):
                        return
                    if prepare and following:
                        prepare(following)
                        following = None
                elif not session.reserve_audio_slot(cancelled):
                    return
                else:
                    self._emit(audio_event(session.request_id, group_index, sample_rate, packet))


class SpeechRuntime:
    """Run the command loop independently of the synthesis worker."""

    def __init__(self, queue: CommandQueue, api: VoXtreamAPI) -> None:
        self.queue = queue
        self.api = api

    def main(self) -> None:
        try:
            while (command := self.queue.get()) is not None:
                try:
                    command.execute(self.api)
                except Exception as error:
                    self.api.report_error(command.request_id, error)
        except EventDeliveryError:
            self.queue.close(discard=True)
