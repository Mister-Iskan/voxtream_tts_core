from threading import Condition, Event

from . import const
from .protocol import SpeakParams


class SpeechSession:
    """Track request cancellation, skipped groups and available audio credits."""

    def __init__(self, request_id: str, params: SpeakParams) -> None:
        self.request_id = request_id
        self.params = params
        self.cancelled = Event()
        self.capacity = const.STREAM_PACKETS if params.stream_version == 2 else const.PREFETCH_PACKETS
        self._available = self.capacity
        self._capacity = Condition()
        self._group_index = -1
        self._group_cancelled = Event()
        self._skip_through_group = -1

    def reserve_audio_slot(self, group_cancelled: Event) -> bool:
        with self._capacity:
            self._capacity.wait_for(lambda: self._available > 0 or group_cancelled.is_set())
            if group_cancelled.is_set():
                return False
            self._available -= 1
            return True

    def acknowledge_audio(self) -> None:
        with self._capacity:
            if self._available < self.capacity:
                self._available += 1
                self._capacity.notify()

    def stop(self) -> None:
        with self._capacity:
            self.cancelled.set()
            self._group_cancelled.set()
            self._capacity.notify_all()

    def skip(self, group_index: int) -> None:
        with self._capacity:
            self._skip_through_group = max(self._skip_through_group, group_index)
            if self._group_index <= self._skip_through_group:
                self._group_cancelled.set()
                self._capacity.notify_all()

    def begin_group(self, index: int) -> Event | None:
        with self._capacity:
            if self.cancelled.is_set() or index <= self._skip_through_group:
                return None
            self._group_index = index
            self._group_cancelled = Event()
            return self._group_cancelled
