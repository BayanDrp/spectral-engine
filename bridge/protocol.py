import base64
import json
import numpy as np

AUDIO = "AUDIO"
SPECTROGRAM = "SPECTROGRAM"
STATS = "STATS"
CONTROL = "CONTROL"
CLIENT_INFO = "CLIENT_INFO"
STATE = "STATE"
ERROR = "ERROR"


def encode(msg: dict) -> str:
    return json.dumps(msg)


def decode(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict) or "type" not in data:
        raise ValueError("message must be a dict with a type field")
    return data


def pack_pcm16(pcm: np.ndarray) -> str:
    """Pack float32 PCM (samples, channels) in [-1, 1] as base64 int16 little-endian."""
    pcm = np.asarray(pcm)
    data = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(data.tobytes()).decode("ascii")


def unpack_pcm16(text: str, channels: int = 2) -> np.ndarray:
    raw = base64.b64decode(text)
    return np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(np.float32) / 32767.0


def pack_u8(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype=np.uint8).tobytes()).decode("ascii")
