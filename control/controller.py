from dataclasses import asdict

from control.filter_state import validate_state
from state import FilterState


class Controller:
    """Validates CONTROL messages and updates the in-memory FilterState."""

    def __init__(self, state: FilterState | None = None):
        self.state = state or FilterState()

    def apply(self, msg: dict) -> FilterState:
        payload = msg.get("state", msg)
        if not isinstance(payload, dict):
            raise ValueError("CONTROL payload must be a dict")
        allowed = {"knob", "filter_strength", "gain", "muted", "custom_bands"}
        extra = set(payload) - allowed
        if extra:
            raise ValueError(f"unknown control fields: {sorted(extra)}")
        candidate = FilterState(
            knob=str(payload.get("knob", self.state.knob)),
            filter_strength=float(payload.get("filter_strength", self.state.filter_strength)),
            gain=float(payload.get("gain", self.state.gain)),
            muted=tuple(payload.get("muted", self.state.muted)),
            custom_bands=tuple(tuple(b) for b in payload.get("custom_bands", self.state.custom_bands)),
        )
        self.state = validate_state(candidate)
        return self.state

    def snapshot(self) -> dict:
        return asdict(self.state)
