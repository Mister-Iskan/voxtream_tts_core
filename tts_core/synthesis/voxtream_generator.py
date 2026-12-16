import json
from collections.abc import Callable
from threading import Lock
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError
from voxtream import generator
from voxtream.config import SpeechGeneratorConfig
from voxtream.resources import resource_path
from voxtream.utils.generator import setup
from voxtream.utils.generator.helpers import configure_cpu_threads

from . import SynthesisError
from .assets import ModelAssets
from .speaker_encoder import SpeakerEncoder

_GENERATOR_INIT_LOCK = Lock()


class VoXtreamGeneratorFactory:
    """Loads the generator settings and supplies an encoder through VoXtream3's hook."""

    def __init__(self, create_speaker_encoder: Callable[[str], SpeakerEncoder]) -> None:
        self._create_speaker_encoder = create_speaker_encoder

    def create(self, assets: ModelAssets) -> generator.SpeechGenerator:
        config_path = resource_path("configs/generator.json")
        config = SpeechGeneratorConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        config.model_repo = str(assets.folder(config.model_repo))
        rates = json.loads(resource_path("configs/speaking_rate.json").read_text(encoding="utf-8"))

        try:
            with (
                _GENERATOR_INIT_LOCK,
                patch.object(generator, "load_speaker_encoder", self._load_speaker_encoder),
                patch.object(setup, "hf_hub_download", assets.model_file),
            ):
                configure_cpu_threads(config.cpu_threads, inter_op_threads=1)
                return generator.SpeechGenerator(config, rates)
        except LocalEntryNotFoundError:
            raise SynthesisError("VoXtream3 weights are missing. Run python -m tts_core --prepare.") from None

    def _load_speaker_encoder(self, config: SpeechGeneratorConfig, device, dtype) -> SpeakerEncoder:
        checkpoint = f"{config.spk_enc_model_name}-{config.spk_enc_dataset}-{config.spk_enc_train_type}"
        return self._create_speaker_encoder(checkpoint)
