import numpy as np
from scipy.io import wavfile


def save_wav(path: str, pcm: np.ndarray, sr: int) -> None:
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 2:
        raise ValueError("pcm must have shape (samples, channels)")
    pcm = np.clip(pcm, -1.0, 1.0)
    pcm_int16 = np.rint(pcm * 32767).astype(np.int16)
    wavfile.write(path, sr, pcm_int16)
