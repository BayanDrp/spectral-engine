import unittest
import numpy as np
from config import Config
from dsp.quantize import precision_step, quantize_spectrum


class QuantizeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        rng = np.random.default_rng(0)
        shape = (self.cfg.CHANNELS, self.cfg.N_FFT // 2 + 1, 20)
        amp = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
        phase = rng.uniform(-np.pi, np.pi, size=shape).astype(np.float32)
        self.Z = (amp * np.exp(1j * phase)).astype(np.complex64)

    def test_precision_step(self):
        self.assertAlmostEqual(precision_step("1.00"), 0.01)
        self.assertAlmostEqual(precision_step("1.00001"), 1e-5)

    def test_invalid_knob(self):
        for bad in ("1", "abc", "1.0a", "1."):
            with self.assertRaises(ValueError):
                precision_step(bad)

    def test_coarser_knob_drops_more(self):
        coarse = quantize_spectrum(self.Z, self.cfg, "1.00")
        fine = quantize_spectrum(self.Z, self.cfg, "1.00001")
        self.assertEqual(coarse.dtype, np.complex64)
        self.assertEqual(fine.dtype, np.complex64)
        self.assertLess(np.count_nonzero(coarse), np.count_nonzero(fine))
        self.assertLess(
            float(np.sqrt(np.mean(np.abs(fine - self.Z) ** 2))),
            float(np.sqrt(np.mean(np.abs(coarse - self.Z) ** 2))),
        )

    def test_amplitude_is_multiple_of_step(self):
        step = precision_step("1.00")
        Q = quantize_spectrum(self.Z, self.cfg, "1.00")
        A = np.abs(Q)
        resid = np.abs(A / step - np.rint(A / step))
        self.assertLess(float(np.max(resid)), 1e-4)

    def test_phase_preserved_for_nonzero(self):
        Q = quantize_spectrum(self.Z, self.cfg, "1.00001")
        mask = np.abs(Q) > 0
        d = np.angle(Q[mask] * np.conj(self.Z[mask]))
        self.assertLess(float(np.max(np.abs(d))), 1e-4)


if __name__ == "__main__":
    unittest.main()
