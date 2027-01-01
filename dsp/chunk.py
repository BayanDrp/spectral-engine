import numpy as np

from state import FilterState
from config import CONFIG
from dsp.stft import stft_channels
from dsp.quantize import quantize_spectrum
from dsp.istft import istft_channels
from dsp.filter import build_mask
from dsp.model import model_mask
from dsp.masks import apply_mask


class ChunkProcessor:
    def __init__(self, cfg=CONFIG, state=None, model=None):
        self.cfg = cfg
        self.state = state or FilterState()
        self.model = model
        self.overlap = cfg.N_FFT - cfg.HOP_LENGTH
        self.tail = np.zeros((self.overlap, cfg.CHANNELS), np.float32)

    def set_state(self, state):       # for future UI tweaks
        self.state = state

    def process(self, pcm):           # pcm: (4410, 2) -> returns (4410, 2)
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 2 or pcm.shape[1] != self.cfg.CHANNELS:
            raise ValueError("pcm must have shape (samples, channels)")
        if len(pcm) < self.overlap:
            raise ValueError("chunk shorter than overlap context")

        # 1. prepend self.tail to pcm
        joined = np.concatenate((self.tail, pcm), axis=0)
        # 2. stft_channels -> quantize_spectrum -> build_mask (or model_mask)
        Z = stft_channels(joined, self.cfg)
        Zq = quantize_spectrum(Z, self.cfg, self.state.knob)
        if self.model is not None:
            mask = model_mask(Zq, self.model)
        else:
            mask = build_mask(Zq, self.cfg, self.state)
        # 3. apply_mask -> istft_channels
        Zf = apply_mask(Zq, mask, self.state.filter_strength, self.state.gain)
        filtered = istft_channels(Zf, self.cfg, length=len(joined))
        # 4. drop first overlap samples (they belong to the old tail)
        # 5. save the last overlap input samples as new self.tail
        self.tail = joined[-self.overlap:, :].copy()
        return filtered[self.overlap:, :]
