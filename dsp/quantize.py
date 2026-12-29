import numpy as np
from config import Config


def precision_step(knob: str) -> float:
    if "." not in knob:
        raise ValueError("knob must be a decimal string like '1.00'")
    whole, frac = knob.split(".", 1)
    if not whole.isdigit() or not frac.isdigit() or not frac:
        raise ValueError("knob must be a decimal string like '1.00'")
    return 10.0 ** (-len(frac))


def quantize_spectrum(Z: np.ndarray, cfg: Config, knob: str) -> np.ndarray:
    step = precision_step(knob)
    A = np.abs(Z)
    phase = np.angle(Z)
    quantized_A = np.round(A / step) * step
    return (quantized_A * np.exp(1j * phase)).astype(np.complex64)
