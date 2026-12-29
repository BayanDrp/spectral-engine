import unittest
import numpy as np
from config import Config
from dsp.stft import stft_channels


class STFTTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.sr = self.cfg.SAMPLE_RATE
        self.n = 44100
        t = np.arange(self.n, dtype=np.float32) / self.sr
        left = 0.5 * np.sin(2 * np.pi * 440 * t)
        right = 0.3 * np.sin(2 * np.pi * 1000 * t)
        self.pcm = np.stack((left, right), axis=1).astype(np.float32)

    def test_shape_and_dtype(self):
        Z = stft_channels(self.pcm, self.cfg)
        self.assertEqual(Z.ndim, 3)
        self.assertEqual(Z.shape[0], self.cfg.CHANNELS)
        self.assertEqual(Z.shape[1], self.cfg.N_FFT // 2 + 1)
        self.assertEqual(Z.dtype, np.complex64)

    def test_frequency_peak(self):
        Z = stft_channels(self.pcm, self.cfg)
        freqs = np.fft.rfftfreq(self.cfg.N_FFT, 1.0 / self.sr)
        peak_left = freqs[np.argmax(np.abs(Z[0, :, 10]))]
        peak_right = freqs[np.argmax(np.abs(Z[1, :, 10]))]
        self.assertLess(abs(peak_left - 440), self.sr / self.cfg.N_FFT + 1e-6)
        self.assertLess(abs(peak_right - 1000), self.sr / self.cfg.N_FFT + 1e-6)

    def test_integer_pcm_scaling(self):
        pcm_int = (self.pcm * 32767).astype(np.int16)
        Z = stft_channels(pcm_int, self.cfg)
        self.assertEqual(Z.dtype, np.complex64)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            stft_channels(np.zeros((100, 2), dtype=np.float32), self.cfg)
        with self.assertRaises(ValueError):
            stft_channels(np.zeros((44100, 1), dtype=np.float32), self.cfg)


if __name__ == "__main__":
    unittest.main()
