import numpy as np
from config import Config

BASS_HZ = (0.0, 250.0)
VOCAL_HZ = (300.0, 3400.0)
HIGHS_HZ = (4000.0, 22050.0)


def band_mask(cfg: Config, low_hz: float, high_hz: float) -> np.ndarray:
    """Return a mask shaped (1, freq_bins, 1), 1 inside [low_hz, high_hz)."""
    if low_hz < 0 or high_hz <= low_hz:
        raise ValueError("require 0 <= low_hz < high_hz")
    freqs = np.fft.rfftfreq(cfg.N_FFT, 1.0 / cfg.SAMPLE_RATE)
    m = ((freqs >= low_hz) & (freqs < high_hz)).astype(np.float32)
    return m[np.newaxis, :, np.newaxis]


def hpss_masks(Z: np.ndarray, kernel_freq: int = 17, kernel_time: int = 17):
    """Return (harmonic, percussive) masks, each shaped like Z."""
    from scipy.ndimage import median_filter

    A = np.abs(Z)
    H = median_filter(A, size=(1, kernel_freq, 1))
    P = median_filter(A, size=(1, 1, kernel_time))
    denom = H + P + 1e-8
    return (H / denom).astype(np.float32), (P / denom).astype(np.float32)


def center_mask(Z: np.ndarray) -> np.ndarray:
    """Return stereo center weight shaped (1, 1, frames)."""
    if Z.shape[0] < 2:
        raise ValueError("center_mask needs stereo channels")
    mid = np.abs(Z[0] + Z[1]).mean(axis=0)
    side = np.abs(Z[0] - Z[1]).mean(axis=0)
    weight = mid / (mid + side + 1e-8)
    return weight[np.newaxis, np.newaxis, :].astype(np.float32)


def bass_mask(cfg: Config) -> np.ndarray:
    return band_mask(cfg, *BASS_HZ)


def highs_mask(cfg: Config) -> np.ndarray:
    return band_mask(cfg, *HIGHS_HZ)


def vocal_mask(cfg: Config, Z: np.ndarray) -> np.ndarray:
    return band_mask(cfg, *VOCAL_HZ) * center_mask(Z)


def build_mask(Z: np.ndarray, cfg: Config, state) -> np.ndarray:
    """Design M in [0, 1], shape (channels, freq_bins, frames), from state.muted."""
    M = np.ones_like(Z.real, dtype=np.float32)
    H, P = None, None

    for name in state.muted:
        if name == "bass":
            M *= 1.0 - bass_mask(cfg)
        elif name == "highs":
            M *= 1.0 - highs_mask(cfg)
        elif name == "vocal":
            M *= 1.0 - vocal_mask(cfg, Z)
        elif name == "drums":
            if H is None:
                H, P = hpss_masks(Z)
            M *= H
        elif name == "melody":
            if H is None:
                H, P = hpss_masks(Z)
            M *= P
        else:
            raise ValueError(f"unknown muted component: {name!r}")

    return M
