from dataclasses import dataclass, field


@dataclass
class FilterState:
    knob: str = "1.00001"
    filter_strength: float = 1.0
    gain: float = 1.0
    muted: tuple[str, ...] = ()
    custom_bands: tuple[tuple[float, float], ...] = field(default_factory=tuple)
