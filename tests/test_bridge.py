import unittest
import numpy as np

from bridge.protocol import AUDIO, SPECTROGRAM, STATS, CONTROL, CLIENT_INFO, encode, decode, pack_pcm16, unpack_pcm16
from bridge.serializers import audio_message, spectrogram_message, stats_message, resample_pcm
from control.controller import Controller
from state import FilterState
from config import CONFIG


class BridgeTests(unittest.TestCase):
    def test_protocol_encode_decode(self):
        msg = {"type": CONTROL, "state": {"knob": "1.00"}}
        self.assertEqual(decode(encode(msg)), msg)
        with self.assertRaises(ValueError):
            decode("[]")

    def test_pcm16_round_trip(self):
        pcm = np.stack((0.5 * np.sin(np.linspace(0, 1, 100)),
                        0.25 * np.sin(np.linspace(0, 2, 100))), axis=1).astype(np.float32)
        out = unpack_pcm16(pack_pcm16(pcm), 2)
        self.assertEqual(out.shape, pcm.shape)
        self.assertLess(float(np.max(np.abs(out - pcm))), 1e-4)

    def test_serializers(self):
        pcm = np.zeros((CONFIG.chunk_frames, 2), dtype=np.float32)
        a = audio_message(pcm, 100.0)
        self.assertEqual(a["type"], AUDIO)
        self.assertEqual(a["samples"], CONFIG.chunk_frames)
        s = spectrogram_message(pcm, CONFIG)
        self.assertEqual(s["type"], SPECTROGRAM)
        self.assertEqual(s["bands"], 128)
        st = stats_message(1.2, 0, 0.0, 1)
        self.assertEqual(st["type"], STATS)

    def test_resample_pcm(self):
        pcm = np.stack((np.sin(np.linspace(0, 20, 4410)),
                        np.cos(np.linspace(0, 20, 4410))), axis=1).astype(np.float32)
        out = resample_pcm(pcm, 44100, 48000)
        self.assertEqual(out.shape, (4800, 2))
        self.assertEqual(out.dtype, np.float32)
        self.assertLess(abs(float(np.max(np.abs(out))) - 1.0), 0.05)
        self.assertIs(resample_pcm(pcm, 44100, 44100), pcm)

    def test_controller(self):
        c = Controller()
        c.apply({"type": CONTROL, "state": {"knob": "1.00", "muted": ["bass"], "gain": 1.2}})
        self.assertEqual(c.state.knob, "1.00")
        self.assertEqual(c.state.muted, ("bass",))
        self.assertAlmostEqual(c.state.gain, 1.2)
        with self.assertRaises(ValueError):
            c.apply({"type": CONTROL, "state": {"gain": -1}})
        with self.assertRaises(ValueError):
            c.apply({"type": CONTROL, "state": {"unknown": 1}})


if __name__ == "__main__":
    unittest.main()
