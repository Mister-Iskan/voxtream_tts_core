import sys
from importlib import import_module
from threading import get_ident
from unittest.mock import patch

import nltk

from . import SynthesisError


def import_backend():
    if "g2p_en.g2p" not in sys.modules:
        original, owner = nltk.download, get_ident()

        def optional_download(resource, *args, **kwargs):
            if get_ident() != owner:
                return original(resource, *args, **kwargs)
            if resource in ("averaged_perceptron_tagger", "cmudict"):
                return False
            raise SynthesisError("Unexpected language resource download.")

        with patch.object(nltk, "download", optional_download):
            import_module("g2p_en")
    return import_module(".voxtream_backend", package=__package__)
