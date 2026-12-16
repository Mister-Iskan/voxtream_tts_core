from unittest import TestCase

from tts_core.audio import pcm_packets


class PcmPacketTests(TestCase):
    def test_pcm_packetizer_preserves_every_sample(self):
        pcm = bytes(range(256)) * 400
        blocks = list(pcm_packets(iter((pcm[:2], pcm[2:23038], pcm[23038:])), 24_000, fast_start=True))
        self.assertEqual([len(block) for block in blocks], [11_520] * 4 + [46_080, 10_240])
        self.assertEqual(b"".join(blocks), pcm)
