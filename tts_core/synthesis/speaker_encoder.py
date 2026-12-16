import hashlib
import os
from pathlib import Path

from onnxruntime import SessionOptions
from redimnet2_onnx import ReDimNet2, download_model, get_model_spec
from torch import Tensor, from_numpy, nn

from .. import const
from . import SynthesisError


class SpeakerEncoder(nn.Module):
    """Adapts the ReDimNet2 ONNX session to the torch module VoXtream3 expects."""

    def __init__(self, encoder: ReDimNet2) -> None:
        super().__init__()
        self._encoder = encoder

    def forward(self, waveform: Tensor) -> Tensor:
        embedding = self._encoder.embed(waveform.detach().float().cpu())
        return from_numpy(embedding).to(waveform)


class SpeakerEncoderFactory:
    """Verifies the checkpoint before opening a CPU ONNX session."""

    def __init__(self, *, download: bool) -> None:
        cache_base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        self._cache_dir = cache_base / "redimnet2-onnx"
        self._download = download

    def create(self, checkpoint: str) -> SpeakerEncoder:
        path = self._verified_speaker_checkpoint(checkpoint)
        return self._create_speaker_encoder(path)

    def _verified_speaker_checkpoint(self, checkpoint: str) -> Path:
        if checkpoint != const.SPEAKER_CHECKPOINT:
            raise SynthesisError("Unknown speaker encoder checkpoint.")

        if self._download:
            path = download_model(checkpoint, self._cache_dir)
        else:
            path = self._cache_dir / "models-v1" / get_model_spec(checkpoint).filename

        if not path.is_file():
            raise SynthesisError("The speaker encoder is missing. Run python -m tts_core --prepare.")

        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != const.SPEAKER_CHECKPOINT_SHA256:
                raise SynthesisError("Speaker encoder checksum mismatch.")
        return path

    @staticmethod
    def _create_speaker_encoder(path: Path) -> SpeakerEncoder:
        options = SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        encoder = ReDimNet2(path, providers=["CPUExecutionProvider"], session_options=options)
        return SpeakerEncoder(encoder).eval()
