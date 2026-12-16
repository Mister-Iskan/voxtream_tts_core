import logging
from base64 import b64encode
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing
from threading import BoundedSemaphore, Condition, Event, Lock, Thread
from typing import Protocol

from . import const
from .audio import pcm_packets
from .dto.requests import SpeechRequest
from .synthesis import SynthesisError
from .synthesis.chunker import TextChunker
from .synthesis.voxtream import VoXtreamEngine
from .text.cleanup import prepare_text_for_tts


class SpeechEngine(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float) -> Iterator[bytes]: ...


class EventDeliveryError(RuntimeError):
    """The host callback failed. The current request is no longer deliverable."""


class SpeechSession:
    """Track request cancellation, skipped groups and available audio credits."""

    def __init__(self, request: SpeechRequest) -> None:
        self.request = request
        self.cancelled = Event()
        self._audio_slots = BoundedSemaphore(const.PREFETCH_PACKETS)
        self._group_lock = Lock()
        self._group_index = -1
        self._group_cancelled = Event()
        self._skip_through_group = -1

    def reserve_audio_slot(self, group_cancelled: Event) -> bool:
        while not group_cancelled.is_set():
            if not self._audio_slots.acquire(timeout=0.1):
                continue
            if group_cancelled.is_set():
                self._audio_slots.release()
                return False
            return True
        return False

    def acknowledge_audio(self) -> None:
        try:
            self._audio_slots.release()
        except ValueError:
            return

    def stop(self) -> None:
        with self._group_lock:
            self.cancelled.set()
            self._group_cancelled.set()

    def skip(self, group_index: int) -> None:
        with self._group_lock:
            self._skip_through_group = max(self._skip_through_group, group_index)
            if self._group_index <= self._skip_through_group:
                self._group_cancelled.set()

    def begin_group(self, index: int) -> Event | None:
        with self._group_lock:
            if self.cancelled.is_set() or index <= self._skip_through_group:
                return None
            self._group_index = index
            self._group_cancelled = Event()
            return self._group_cancelled


def prepare_playback_groups(request: SpeechRequest) -> list[str]:
    text = prepare_text_for_tts(request.text) if request.cleanup else " ".join(request.text.split())
    return TextChunker.playback_groups(text)


class SpeechRuntime:
    def __init__(
        self,
        emit: Callable[[dict[str, object]], None],
        engine_factory: Callable[[], SpeechEngine] = VoXtreamEngine,
    ) -> None:
        self._receiver = emit
        self._engine_factory = engine_factory
        self._engine = None
        self._condition = Condition()
        self._active: SpeechSession | None = None
        self._pending: SpeechSession | None = None
        self._closed = False
        self._worker = Thread(target=self._serve, name="voxtream-synthesis", daemon=True)
        self._worker.start()

    def _emit(self, event: dict[str, object]) -> None:
        try:
            self._receiver(event)
        except Exception as error:  # noqa: BLE001
            logging.getLogger(__name__).warning("Event delivery failed (%s)", type(error).__name__)
            raise EventDeliveryError from None

    def submit(self, request: SpeechRequest) -> None:
        with self._condition:
            if self._closed or not self._worker.is_alive():
                raise RuntimeError("The synthesis runtime has stopped.")
            if self._active is not None:
                self._active.stop()
            self._pending = SpeechSession(request)
            self._condition.notify()

    def _find_session(self, request_id: str) -> SpeechSession | None:
        for session in (self._pending, self._active):
            if session is not None and session.request.request_id == request_id:
                return session
        return None

    def cancel(self, request_id: str) -> None:
        with self._condition:
            if self._pending is not None and self._pending.request.request_id == request_id:
                self._pending = None
            if self._active is not None and self._active.request.request_id == request_id:
                self._active.stop()

    def skip(self, request_id: str, sentence_index: int) -> None:
        with self._condition:
            session = self._find_session(request_id)
            if session is not None:
                session.skip(sentence_index)

    def consumed(self, request_id: str) -> None:
        with self._condition:
            if self._active is not None and self._active.request.request_id == request_id:
                self._active.acknowledge_audio()

    def close(self, timeout: float = 1.0) -> bool:
        with self._condition:
            self._closed = True
            self._pending = None
            if self._active is not None:
                self._active.stop()
            self._condition.notify()
        self._worker.join(timeout=timeout)
        return not self._worker.is_alive()

    def _take_session(self) -> SpeechSession | None:
        """Claim pending work. Closing the runtime clears the pending session."""
        with self._condition:
            self._condition.wait_for(lambda: self._pending is not None or self._closed)
            self._active, self._pending = self._pending, None
            return self._active

    def _serve(self) -> None:
        while (session := self._take_session()) is not None:
            try:
                self._synthesize(session)
            except EventDeliveryError:
                session.stop()
            finally:
                with self._condition:
                    self._active = None

    def _synthesize(self, session: SpeechSession) -> None:
        request = session.request
        try:
            if session.cancelled.is_set():
                return
            groups = prepare_playback_groups(request)
            if not groups:
                raise SynthesisError("The text is empty after cleanup.")
            if session.cancelled.is_set():
                return

            self._emit({"id": request.request_id, "event": "started", "totalSentences": len(groups)})
            engine = self._get_engine()
            sample_rate = engine.sample_rate
            for group_index, group_text in enumerate(groups):
                if session.cancelled.is_set():
                    return
                group_cancelled = session.begin_group(group_index)
                if group_cancelled is None:
                    continue
                frames = engine.iter_pcm(
                    group_text, request.language, request.voice, group_cancelled,
                    speaking_rate=request.speaking_rate,
                )
                self._send_group_audio(session, group_index, sample_rate, group_cancelled, frames)
        except EventDeliveryError:
            raise
        except SynthesisError as error:
            result = {"event": "error", "error": str(error)}
        except Exception as error:  # noqa: BLE001
            result = {"event": "error", "error": f"VoXtream3 synthesis failed ({type(error).__name__})."}
        else:
            result = {"event": "completed"}

        if not session.cancelled.is_set():
            self._emit({"id": request.request_id, **result})

    def _get_engine(self) -> SpeechEngine:
        if self._engine is None:
            self._engine = self._engine_factory()
        return self._engine

    def _send_group_audio(
        self, session: SpeechSession, group_index: int, sample_rate: int, group_cancelled: Event,
        frames: Iterator[bytes],
    ) -> None:
        with ExitStack() as resources:
            close_frames = getattr(frames, "close", None)
            if close_frames is not None:
                resources.callback(close_frames)
            packets = resources.enter_context(closing(pcm_packets(frames, sample_rate, fast_start=group_index == 0)))
            for packet in packets:
                if not session.reserve_audio_slot(group_cancelled):
                    return
                self._emit({
                    "id": session.request.request_id, "event": "audio", "sentenceIndex": group_index,
                    "mimeType": "audio/pcm", "sampleRate": sample_rate, "channels": 1,
                    "sampleFormat": "s16le", "audioBase64": b64encode(packet).decode("ascii"),
                })
