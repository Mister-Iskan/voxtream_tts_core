from base64 import b64encode
from collections.abc import Iterator

from . import const
from .synthesis import SynthesisError


def audio_event(request_id: str, group_index: int, sample_rate: int, packet: bytes) -> dict[str, object]:
    return {
        "id": request_id, "event": "audio", "sentenceIndex": group_index,
        "mimeType": "audio/pcm", "sampleRate": sample_rate, "channels": 1,
        "sampleFormat": "s16le", "audioBase64": b64encode(packet).decode("ascii"),
    }


def pcm_packets(frames: Iterator[bytes], sample_rate: int, *, fast_start: bool, uniform: bool = False) -> Iterator[bytes]:
    if sample_rate < const.MIN_PCM_SAMPLE_RATE:
        raise SynthesisError("Invalid PCM sample rate.")

    startup_bytes = sample_rate * const.PCM_START_MS // 1000 * const.PCM_SAMPLE_BYTES
    steady_bytes = startup_bytes if uniform else sample_rate * const.PCM_PACKET_MS // 1000 * const.PCM_SAMPLE_BYTES
    startup_packets_left = const.PCM_START_PACKETS if fast_start else 0
    pending_packet = bytearray()
    for frame in frames:
        if len(frame) % const.PCM_SAMPLE_BYTES:
            raise SynthesisError("Invalid PCM frame.")
        remaining_frame = memoryview(frame)
        while remaining_frame:
            target_bytes = startup_bytes if startup_packets_left else steady_bytes
            take = min(target_bytes - len(pending_packet), len(remaining_frame))
            pending_packet.extend(remaining_frame[:take])
            remaining_frame = remaining_frame[take:]
            if len(pending_packet) != target_bytes:
                continue
            yield bytes(pending_packet)
            pending_packet.clear()
            if startup_packets_left:
                startup_packets_left -= 1
    if pending_packet:
        yield bytes(pending_packet)
