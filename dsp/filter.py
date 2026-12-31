import numpy as np
from config import Config

COMPONENTS = {
    "bass": {"kind": "band", "range": (0.0, 250.0)},
    "highs": {"kind": "band", "range": (4000.0, 22050.0)},
    "vocal": {"kind": "band_center", "range": (300.0, 3400.0)},
    "drums": {"kind": "hpss", "part": "percussive"},
    "melody": {"kind": "hpss", "part": "harmonic"},
}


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


def center_mask(Z: np.ndarray, smooth_frames: int = 9) -> np.ndarray:
    """Return smoothed stereo center weight shaped (1, 1, frames)."""
    from scipy.ndimage import uniform_filter1d

    if Z.shape[0] < 2:
        raise ValueError("center_mask needs stereo channels")
    mid = np.abs(Z[0] + Z[1]).mean(axis=0)
    side = np.abs(Z[0] - Z[1]).mean(axis=0)
    weight = mid / (mid + side + 1e-8)
    weight = uniform_filter1d(weight, size=smooth_frames, mode="nearest")
    return weight[np.newaxis, np.newaxis, :].astype(np.float32)


def component_mask(name: str, Z: np.ndarray, cfg: Config, H, P) -> np.ndarray:
    """Return the removal mask for one named component."""
    spec = COMPONENTS[name]
    if spec["kind"] == "band":
        return band_mask(cfg, *spec["range"])
    if spec["kind"] == "band_center":
        return band_mask(cfg, *spec["range"]) * center_mask(Z)
    return P if spec["part"] == "percussive" else H


def build_mask(Z: np.ndarray, cfg: Config, state) -> np.ndarray:
    """Design M in [0, 1], shape (channels, freq_bins, frames), from state."""
    M = np.ones_like(Z.real, dtype=np.float32)
    H, P = None, None

    for name in state.muted:
        if name in ("drums", "melody") and H is None:
            H, P = hpss_masks(Z)
        M *= 1.0 - component_mask(name, Z, cfg, H, P)

    for low_hz, high_hz in state.custom_bands:
        M *= 1.0 - band_mask(cfg, low_hz, high_hz)

    return M
