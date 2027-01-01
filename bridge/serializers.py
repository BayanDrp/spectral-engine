import numpy as np
from config import CONFIG
from dsp.stft import stft_channels
from bridge.protocol import AUDIO, SPECTROGRAM, STATS, pack_pcm16, pack_u8

SPEC_BANDS = 128
SPEC_DB_MIN = -70.0
SPEC_DB_MAX = 0.0


def resample_pcm(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Linear resample of float PCM (samples, channels) along the time axis."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm
    n = len(pcm)
    new_n = max(1, int(round(n * dst_sr / src_sr)))
    pos = np.linspace(0, n - 1, new_n, dtype=np.float64)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None]
    return (pcm[i0] * (1.0 - w) + pcm[i1] * w).astype(np.float32)


def audio_message(pcm: np.ndarray, ts_ms: float, src_sr: int = CONFIG.SAMPLE_RATE,
                  dst_sr: int | None = None) -> dict:
    out = resample_pcm(pcm, src_sr, dst_sr or src_sr)
    return {
        "type": AUDIO,
        "ts_ms": round(ts_ms, 2),
        "samples": len(out),
        "channels": out.shape[1],
        "pcm16": pack_pcm16(out),
    }


def spectrogram_message(pcm: np.ndarray, cfg=CONFIG, bands: int = SPEC_BANDS) -> dict:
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
