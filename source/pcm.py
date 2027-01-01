import subprocess
from pathlib import Path
import numpy as np
from config import Config


def load(path: str, cfg: Config) -> np.ndarray:
    # path should be a file supported by ffmpeg
    if not Path(path).exists():
        raise FileNotFoundError(f"File not found: {path}")

    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ar", str(cfg.SAMPLE_RATE),
        "-ac", str(cfg.CHANNELS),  # upmix mono to stereo, downmix >2 to stereo
        "pipe:1",
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr.decode(errors='replace')}")
    if not result.stdout:
        raise ValueError(f"no audio data decoded from {path}")

    pcm = np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0
    return pcm.reshape(-1, cfg.CHANNELS)
