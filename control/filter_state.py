from dataclasses import dataclass

from state import FilterState

VALID_COMPONENTS = frozenset({"bass", "drums", "melody", "vocal", "highs"})


@dataclass
class FilterStateConfig:
    strength_range: tuple[float, float] = (0.0, 1.0)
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
        if name not in VALID_COMPONENTS:
            raise ValueError(f"unknown muted component: {name!r}")
    return state
