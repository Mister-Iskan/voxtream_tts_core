import hashlib
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save


Encoding = tuple[torch.Tensor, torch.Tensor]


def _read(path: Path) -> Encoding | None:
    try:
        with path.open("rb") as source:
            digest = source.read(32)
            data = source.read(128 * 1024 + 1)
        if len(data) > 128 * 1024 or hashlib.sha256(data).digest() != digest:
            return None
        tensors = load(data)
        codes, speaker = tensors["codes"], tensors["speaker"]
        if (codes.dtype != torch.int64 or codes.ndim != 3 or codes.shape[:2] != (1, 32)
                or not 1 <= codes.size(2) <= 251 or codes.min() < 0 or codes.max() >= 2048
                or speaker.shape != (1, 192) or speaker.dtype != torch.float32 or not speaker.isfinite().all()):
            return None
        return codes, speaker
    except (OSError, KeyError, ValueError, RuntimeError, SafetensorError):
        return None


def cached_prompt(source: bytes, encode: Callable[[], Encoding]) -> Encoding:
    directory = os.getenv("VOXTREAM_PROMPT_CACHE")
    if not directory or not Path(directory).is_absolute():
        return encode()
    root = Path(directory)
    if root.is_symlink() or root.is_junction():
        return encode()
    identity = hashlib.sha256(b"voxtream-0.3.0/pcm-v1")
    identity.update(Path(__file__).with_name("assets.json").read_bytes())
    identity.update(source)
    path = root / (identity.hexdigest() + ".safetensors")
    if not path.is_symlink() and path.is_file() and (cached := _read(path)) is not None:
        return cached
    codes, speaker = encode()
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = save({"codes": codes.contiguous(), "speaker": speaker.contiguous()})
        with NamedTemporaryFile(dir=root, delete_on_close=False) as output:
            output.write(hashlib.sha256(data).digest())
            output.write(data)
            output.close()
            os.replace(output.name, path)
    except (OSError, ValueError, RuntimeError, SafetensorError):
        pass
    return codes, speaker
