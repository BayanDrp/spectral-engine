import numpy as np


def apply_mask(
    Z: np.ndarray,
    M: np.ndarray,
    filter_strength: float,
    gain: float,
) -> np.ndarray:
    """Apply designed mask M to Z with separate strength and gain."""
    if not 0.0 <= filter_strength <= 1.0:
        raise ValueError("filter_strength must be in [0, 1]")
    if gain < 0.0:
        raise ValueError("gain must be non-negative")

    M_eff = (1.0 - filter_strength) + filter_strength * M
    return (Z * M_eff * gain).astype(np.complex64)
