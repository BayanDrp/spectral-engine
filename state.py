from dataclasses import dataclass


@dataclass
class FilterState:
    knob: str = "1.00001"
    filter_strength: float = 1.0
    gain: float = 1.0
    muted: tuple[str, ...] = ()
