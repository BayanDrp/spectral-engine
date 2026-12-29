import numpy as np
from config import Config


def istft_channels(Z: np.ndarray, cfg: Config, length: int | None = None) -> np.ndarray:
    """Rebuild PCM from Z shaped (channels, freq_bins, frames).

    Uses inverse rFFT with Hann synthesis window and overlap-add COLA
    normalization. Returns float32 array shaped (samples, channels).
    """
    Z = np.asarray(Z)
    if Z.ndim != 3:
        raise ValueError("Z must have shape (channels, freq_bins, frames)")

    channels, freq_bins, n_frames = Z.shape
    expected_bins = cfg.N_FFT // 2 + 1
    if freq_bins != expected_bins:
        raise ValueError(f"Z has {freq_bins} bins, expected {expected_bins}")

    window = np.hanning(cfg.N_FFT).astype(np.float64)
    win_sq = window * window
    out_len = cfg.N_FFT + (n_frames - 1) * cfg.HOP_LENGTH

    acc = np.zeros((channels, out_len), dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)

    for frame_idx in range(n_frames):
        start = frame_idx * cfg.HOP_LENGTH
        frame = np.fft.irfft(Z[:, :, frame_idx], n=cfg.N_FFT, axis=-1)
        acc[:, start:start + cfg.N_FFT] += frame * window
        norm[start:start + cfg.N_FFT] += win_sq

    out = np.divide(
        acc,
        norm[np.newaxis, :],
        out=np.zeros_like(acc),
        where=norm[np.newaxis, :] > 1e-12,
    )

    if length is not None:
        if length < 0:
            raise ValueError("length must be non-negative")
        offset = cfg.N_FFT // 2
        start = offset
        stop = offset + length
        if stop <= out.shape[1]:
            out = out[:, start:stop]
        else:
            pad = np.zeros((channels, stop - out.shape[1]), dtype=np.float64)
            out = np.concatenate((out[:, start:], pad), axis=1)

    return np.transpose(out.astype(np.float32), (1, 0))
