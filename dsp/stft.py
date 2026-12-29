import numpy as np
from config import Config



def stft_channels(pcm: np.ndarray, cfg: Config) -> np.ndarray:
    """Compute the STFT and return a matrix shaped (channels, frequency_bins, frames)."""
    x = np.asarray(pcm)

    if x.ndim == 1:
        # Mono audio: add a channel axis
        x = x[:, np.newaxis]
    elif x.ndim != 2:
        raise ValueError("pcm must have shape (samples,) or (samples, channels)")

    if x.shape[1] != cfg.CHANNELS:
        raise ValueError(
            f"pcm has {x.shape[1]} channels, but cfg.CHANNELS is {cfg.CHANNELS}"
        )

    if cfg.N_FFT <= 0 or cfg.HOP_LENGTH <= 0 or cfg.SAMPLE_RATE <= 0:
        raise ValueError("N_FFT, HOP_LENGTH, and SAMPLE_RATE must be positive")

    if x.shape[0] < cfg.N_FFT:
        raise ValueError(
            f"Number of samples ({x.shape[0]}) is less than N_FFT ({cfg.N_FFT})"
        )

    # Convert integer PCM samples to float
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        scale = max(abs(info.min), info.max)
        x = x.astype(np.float32) / scale
    else:
        x = x.astype(np.float32)

    if cfg.WINDOW.lower() == "hann":
        window = np.hanning(cfg.N_FFT).astype(np.float32)
    else:
        raise ValueError(f"Unsupported window: {cfg.WINDOW!r}")

    # Pad the tail so the last sample belongs to a frame.
    # Without this, up to HOP_LENGTH - 1 samples are left uncovered and cannot
    # be rebuilt by ISTFT.
    n_samples = x.shape[0]
    n_frames = 1 + (n_samples - 1) // cfg.HOP_LENGTH
    pad_total = cfg.N_FFT + (n_frames - 1) * cfg.HOP_LENGTH - n_samples
    if pad_total > 0:
        x = np.pad(x, ((0, pad_total), (0, 0)), mode="constant")

    # Shape: (frames, channels, N_FFT)
    frames = np.lib.stride_tricks.sliding_window_view(
        x, cfg.N_FFT, axis=0
    )[::cfg.HOP_LENGTH]

    # Apply the FFT to the samples in each frame.
    # Initial output shape: (frames, channels, frequency_bins)
    spectrum = np.fft.rfft(
        frames * window[np.newaxis, np.newaxis, :],
        axis=-1,
    )

    # Final shape: (channels, frequency_bins, frames)
    return np.transpose(spectrum, (1, 2, 0))
