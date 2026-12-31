from dataclasses import dataclass

from state import FilterState
from dsp.filter import COMPONENTS

NYQUIST_HZ = 22050.0


@dataclass
class FilterStateConfig:
    gain_max: float = 4.0


def validate_state(state: FilterState, cfg: FilterStateConfig | None = None) -> FilterState:
    cfg = cfg or FilterStateConfig()
    if not 0.0 <= state.filter_strength <= 1.0:
        raise ValueError("filter_strength must be in [0, 1]")
    if not 0.0 <= state.gain <= cfg.gain_max:
        raise ValueError(f"gain must be in [0, {cfg.gain_max}]")
    if "." not in state.knob:
        raise ValueError("knob must be a decimal string like '1.00'")
    for name in state.muted:
        if name not in COMPONENTS:
            raise ValueError(f"unknown muted component: {name!r}")
    for band in state.custom_bands:
        if len(band) != 2:
            raise ValueError("custom band must be a (low_hz, high_hz) pair")
        low, high = band
        if low < 0 or high <= low or high > NYQUIST_HZ:
            raise ValueError(f"custom band out of range: {band!r}")
    return state
