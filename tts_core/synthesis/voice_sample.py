import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import BinaryIO, NamedTuple

from .. import const
from . import SynthesisError

_MPEG1_KBPS = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG2_KBPS = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)


def matches_unindexed_mp3(data: bytes, rate: int, decoded: int) -> bool:
    """Without a seek header, libsndfile estimates duration. Check actual Layer III frame boundaries instead."""
    offset = 0
    if data.startswith(b"ID3"):
        tag_size = 0
        for byte in data[6:10]:
            tag_size = (tag_size << 7) | byte
        offset = 10 + tag_size
    end = len(data) - 128 if data[-128:-125] == b"TAG" else len(data)
    mpeg1 = rate >= 32_000
    bitrates = _MPEG1_KBPS if mpeg1 else _MPEG2_KBPS
    samples_per_frame = 1152 if mpeg1 else 576
    frame_count, remainder = divmod(decoded, samples_per_frame)
    if remainder:
        return False
    for _ in range(frame_count):
        if offset + 4 > end or data[offset] != 0xFF or data[offset + 1] & 0xE6 != 0xE2:
            return False
        flags = data[offset + 2]
        kbps = bitrates[flags >> 4]
        if not kbps:
            return False
        padding = (flags >> 1) & 1
        offset += samples_per_frame * 125 * kbps // rate + padding
    return offset == end


class VoiceFingerprint(NamedTuple):
    path: Path
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


class VoiceSample:
    """Hold the selected file open across metadata checks and snapshotting."""

    def __init__(self, directory: Path, voice: str) -> None:
        name = Path(voice)
        if not all((name.name == voice, "\\" not in voice, "\0" not in voice, name.suffix.lower() == const.VOICE_SAMPLE_SUFFIX)):
            raise SynthesisError("Provide an MP3 filename from the configured voices directory.")
        self.path = directory / name

    def _open(self) -> int:
        directory = self.path.parent
        before = directory.lstat()
        if not S_ISDIR(before.st_mode):
            raise FileNotFoundError
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        if os.open in os.supports_dir_fd:
            fd = os.open(directory, flags | os.O_DIRECTORY)
            try:
                if not os.path.samestat(before, os.fstat(fd)):
                    raise FileNotFoundError
                return os.open(self.path.name, flags, dir_fd=fd)
            finally:
                os.close(fd)
        return os.open(self.path, flags)

    @contextmanager
    def open(self) -> Iterator[tuple[VoiceFingerprint, BinaryIO]]:
        try:
            expected = self.path.lstat()
            if not S_ISREG(expected.st_mode):
                raise FileNotFoundError
            source = os.fdopen(self._open(), "rb")
        except OSError:
            raise SynthesisError("Voice sample not found in the configured voices directory.") from None
        with source:
            info = os.fstat(source.fileno())
            if not os.path.samestat(expected, info):
                raise SynthesisError("The voice sample changed. Retry the request.")
            if not 0 < info.st_size <= const.MAX_VOICE_SAMPLE_BYTES:
                raise SynthesisError(f"The MP3 sample must be at most {const.MAX_VOICE_SAMPLE_MIB} MiB.")
            fingerprint = VoiceFingerprint(
                path=self.path,
                device=info.st_dev,
                inode=info.st_ino,
                size=info.st_size,
                mtime_ns=info.st_mtime_ns,
                ctime_ns=info.st_ctime_ns,
            )
            yield fingerprint, source

    @staticmethod
    def read_verified(source: BinaryIO, fingerprint: VoiceFingerprint) -> bytes:
        """Check that the open file still matches the voice cache entry after reading."""
        data = source.read(const.MAX_VOICE_SAMPLE_BYTES + 1)
        after = os.fstat(source.fileno())
        if not all((
            len(data) == fingerprint.size,
            after.st_mtime_ns == fingerprint.mtime_ns,
            after.st_ctime_ns == fingerprint.ctime_ns,
        )):
            raise SynthesisError("The voice sample changed while reading it. Retry the request.")
        return data
