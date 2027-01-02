import numpy as np
from config import CONFIG
from dsp.stft import stft_channels
from bridge.protocol import AUDIO, SPECTROGRAM, STATS, pack_pcm16, pack_u8

SPEC_BANDS = 128
SPEC_DB_MIN = -70.0
SPEC_DB_MAX = 0.0


def audio_message(pcm: np.ndarray, ts_ms: float) -> dict:
    """Pack 44100 Hz float PCM (samples, channels) as int16 for the browser."""
    return {
        "type": AUDIO,
        "ts_ms": round(ts_ms, 2),
        "samples": len(pcm),
        "channels": pcm.shape[1],
        "pcm16": pack_pcm16(pcm),
    }


def spectrogram_message(pcm: np.ndarray, cfg=CONFIG, bands: int = SPEC_BANDS,
                        ts_ms: float = 0.0) -> dict:
    """Downsample filtered PCM into one log-spaced dB column per chunk."""
    Z = stft_channels(pcm, cfg)
    mag = np.abs(Z).mean(axis=(0, 2))          # (freq_bins,)
    freqs = np.fft.rfftfreq(cfg.N_FFT, 1.0 / cfg.SAMPLE_RATE)
    edges = np.geomspace(max(freqs[1], 20.0), freqs[-1], bands + 1)
    idx = np.clip(np.searchsorted(freqs, edges), 0, len(freqs) - 1)
    col = np.zeros(bands, dtype=np.float32)
    for i in range(bands):
        seg = mag[idx[i]:max(idx[i + 1], idx[i] + 1)]
        col[i] = float(seg.mean()) if len(seg) else 0.0
    db = 20.0 * np.log10(col + 1e-8)
    norm = np.clip((db - SPEC_DB_MIN) / (SPEC_DB_MAX - SPEC_DB_MIN), 0.0, 1.0)
    return {
        "type": SPECTROGRAM,
        "ts_ms": round(ts_ms, 2),
        "bands": bands,
        "db_min": SPEC_DB_MIN,
        "db_max": SPEC_DB_MAX,
        "data": pack_u8((norm * 255.0).round().astype(np.uint8)),
    }


def stats_message(proc_ms: float, chunk_idx: int, ts_ms: float, clients: int) -> dict:
    return {
        "type": STATS,
        "chunk": chunk_idx,
        "ts_ms": round(ts_ms, 2),
        "proc_ms": round(proc_ms, 2),
        "clients": clients,
    }
