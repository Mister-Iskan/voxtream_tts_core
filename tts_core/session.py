from collections import deque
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
        self._pending: deque[tuple[int, bytes]] = deque()
        self._sent: deque[int] = deque()
        self._queued_bytes = 0
        self._finished = False

    def enqueue(self, index: int, packet: bytes) -> bool:
        if len(packet) > const.LOOKAHEAD_BYTES:
            raise ValueError("PCM packet exceeds the lookahead limit.")
        with self._capacity:
            self._capacity.wait_for(lambda: self._queued_bytes + len(packet) <= const.LOOKAHEAD_BYTES
                                    or self._group_cancelled.is_set())
            if self._group_cancelled.is_set():
                return False
            self._pending.append((index, packet))
            self._queued_bytes += len(packet)
            self._capacity.notify_all()
            return True

    def finish(self, *, discard: bool = False) -> None:
        with self._capacity:
            if discard:
                self._pending.clear()
                self._queued_bytes = 0
            self._finished = True
            self._capacity.notify_all()

    def next_packet(self) -> tuple[int, bytes] | None:
        with self._capacity:
            self._capacity.wait_for(lambda: self.cancelled.is_set() or (self._finished and not self._pending)
                                    or (self._pending and self._available > 0))
            if self.cancelled.is_set() or not self._pending:
                return None
            index, packet = self._pending.popleft()
            self._queued_bytes -= len(packet)
            self._sent.append(index)
            self._available -= 1
            self._capacity.notify_all()
            return index, packet

    def _within_lookahead(self, index: int) -> bool:
        if self._sent:
            first = self._sent[0]
        elif self._pending:
            first = self._pending[0][0]
        else:
            return True
        return index <= first + const.LOOKAHEAD_GROUPS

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
                if self._sent:
                    self._sent.popleft()
                self._capacity.notify_all()

    def stop(self) -> None:
        with self._capacity:
            self.cancelled.set()
            self._group_cancelled.set()
            self._pending.clear()
            self._queued_bytes = 0
            self._capacity.notify_all()

    def skip(self, group_index: int) -> None:
        with self._capacity:
            self._skip_through_group = max(self._skip_through_group, group_index)
            while self._pending and self._pending[0][0] <= self._skip_through_group:
                self._queued_bytes -= len(self._pending.popleft()[1])
            if self._group_index <= self._skip_through_group:
                self._group_cancelled.set()
            self._capacity.notify_all()

    def begin_group(self, index: int) -> Event | None:
        with self._capacity:
            self._capacity.wait_for(lambda: self.cancelled.is_set() or index <= self._skip_through_group
                                    or self._within_lookahead(index))
            if self.cancelled.is_set() or index <= self._skip_through_group:
                return None
            self._group_index = index
            self._group_cancelled = Event()
            return self._group_cancelled
