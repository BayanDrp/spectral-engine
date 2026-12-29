import unittest
import numpy as np
from config import Config
from dsp.stft import stft_channels
from dsp.istft import istft_channels


class ISTFTTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.sr = self.cfg.SAMPLE_RATE
        self.n = 44100
        t = np.arange(self.n, dtype=np.float32) / self.sr
        left = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1000 * t)
        right = 0.3 * np.sin(2 * np.pi * 660 * t)
        self.pcm = np.stack((left, right), axis=1).astype(np.float32)

    def test_round_trip_error(self):
        Z = stft_channels(self.pcm, self.cfg)
        rebuilt = istft_channels(Z, self.cfg, length=self.n)
        self.assertEqual(rebuilt.shape, self.pcm.shape)
        rms = float(np.sqrt(np.mean((rebuilt - self.pcm) ** 2)))
        self.assertLess(rms, 1e-4, f"RMS error too large: {rms}")

    def test_chunked_matches_full(self):
        overlap = self.cfg.N_FFT - self.cfg.HOP_LENGTH
        boundary = 40 * self.cfg.HOP_LENGTH
        parts = []
        for start, end in ((0, boundary), (boundary, self.n)):
            ctx_start = max(0, start - overlap)
            context_len = start - ctx_start
            chunk = self.pcm[ctx_start:end]
            Z = stft_channels(chunk, self.cfg)
            rebuilt = istft_channels(Z, self.cfg, length=len(chunk))
            parts.append(rebuilt[context_len:])
        chunked = np.concatenate(parts, axis=0)
        rms = float(np.sqrt(np.mean((chunked - self.pcm) ** 2)))
        self.assertLess(rms, 1e-4, f"chunk boundary RMS error too large: {rms}")

    def test_silence_and_impulse(self):
        silence = np.zeros((self.cfg.N_FFT + self.cfg.HOP_LENGTH, 2), dtype=np.float32)
        Z = stft_channels(silence, self.cfg)
        rebuilt = istft_channels(Z, self.cfg, length=len(silence))
        self.assertLess(float(np.max(np.abs(rebuilt))), 1e-5)

        impulse = np.zeros_like(silence)
        impulse[100, 0] = 1.0
        Z = stft_channels(impulse, self.cfg)
        rebuilt = istft_channels(Z, self.cfg, length=len(impulse))
        self.assertAlmostEqual(float(rebuilt[100, 0]), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
