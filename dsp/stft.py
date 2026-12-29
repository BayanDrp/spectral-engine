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

    window = np.hanning(cfg.N_FFT).astype(np.float32)

    # Center pad both sides so every original sample has full window overlap.
    # Without left padding, masking can blow up at the first few samples where
    # the overlap-add window sum is near zero.
    n_samples = x.shape[0]
    pad_left = cfg.N_FFT // 2
    min_len = n_samples + pad_left + cfg.N_FFT // 2
    padded_len = min_len + (-(min_len - cfg.N_FFT)) % cfg.HOP_LENGTH
    x = np.pad(
        x,
        ((pad_left, padded_len - n_samples - pad_left), (0, 0)),
        mode="constant",
    )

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
