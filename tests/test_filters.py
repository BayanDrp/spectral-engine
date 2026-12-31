import unittest
import numpy as np
from config import Config
from state import FilterState
from control.filter_state import validate_state
from dsp.quantize import precision_step, quantize_spectrum
from dsp.filter import build_mask, band_mask
from dsp.masks import apply_mask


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


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.shape = (self.cfg.CHANNELS, self.cfg.N_FFT // 2 + 1, 12)
        rng = np.random.default_rng(1)
        amp = rng.uniform(0.1, 1.0, size=self.shape).astype(np.float32)
        phase = rng.uniform(-np.pi, np.pi, size=self.shape).astype(np.float32)
        self.Z = (amp * np.exp(1j * phase)).astype(np.complex64)

    def test_build_mask_bass(self):
        state = validate_state(FilterState(muted=("bass",)))
        M = build_mask(self.Z, self.cfg, state)
        self.assertEqual(M.shape, self.shape)
        bass = band_mask(self.cfg, 0, 250)
        self.assertAlmostEqual(float(M[0, bass[0, :, 0] == 1].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(M[0, bass[0, :, 0] == 0].mean()), 1.0, places=5)

    def test_strength_and_gain_separate(self):
        state = validate_state(FilterState(muted=("bass",)))
        M = build_mask(self.Z, self.cfg, state)
        passthrough = apply_mask(self.Z, M, 0.0, 1.0)
        full = apply_mask(self.Z, M, 1.0, 1.0)
        boosted = apply_mask(self.Z, M, 0.0, 2.0)
        self.assertLess(float(np.max(np.abs(passthrough - self.Z))), 1e-5)
        self.assertLess(float(np.max(np.abs(boosted - 2.0 * self.Z))), 1e-5)
        self.assertLess(np.count_nonzero(full), np.count_nonzero(passthrough))

    def test_apply_mask_validation(self):
        M = np.ones(self.shape, dtype=np.float32)
        with self.assertRaises(ValueError):
            apply_mask(self.Z, M, -0.1, 1.0)
        with self.assertRaises(ValueError):
            apply_mask(self.Z, M, 1.1, 1.0)
        with self.assertRaises(ValueError):
            apply_mask(self.Z, M, 1.0, -1.0)

    def test_custom_bands(self):
        state = validate_state(FilterState(custom_bands=((100.0, 200.0),)))
        M = build_mask(self.Z, self.cfg, state)
        b = band_mask(self.cfg, 100.0, 200.0)
        self.assertAlmostEqual(float(M[0, b[0, :, 0] == 1].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(M[0, b[0, :, 0] == 0].mean()), 1.0, places=5)

    def test_component_registry(self):
        from dsp.filter import COMPONENTS

        self.assertEqual(
            set(COMPONENTS),
            {"bass", "highs", "vocal", "drums", "melody"},
        )

    def test_state_validation(self):
        validate_state(FilterState())
        with self.assertRaises(ValueError):
            validate_state(FilterState(muted=("unknown",)))
        with self.assertRaises(ValueError):
            validate_state(FilterState(filter_strength=2.0))
        with self.assertRaises(ValueError):
            validate_state(FilterState(gain=-1.0))
        with self.assertRaises(ValueError):
            validate_state(FilterState(knob="bad"))
        with self.assertRaises(ValueError):
            validate_state(FilterState(custom_bands=((-1.0, 100.0),)))
        with self.assertRaises(ValueError):
            validate_state(FilterState(custom_bands=((100.0, 30000.0),)))


if __name__ == "__main__":
    unittest.main()
