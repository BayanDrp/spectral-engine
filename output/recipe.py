import hashlib
import json
import os
from dataclasses import asdict, dataclass
from config import Config
from state import FilterState


@dataclass
class Recipe:
    version: str
    input_name: str
    input_sha256: str
    sample_rate: int
    n_fft: int
    hop_length: int
    knob: str
    precision_step: float
    filter_strength: float
    gain: float
    muted: list[str]
    custom_bands: list[list[float]]
    kept_ratio: float
    rms_in: float
    rms_out: float


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_recipe(
    input_path: str,
    cfg: Config,
    state: FilterState,
    step: float,
    kept_ratio: float,
    rms_in: float,
    rms_out: float,
) -> Recipe:
    return Recipe(
        version=cfg.RECIPE_VERSION,
        input_name=os.path.basename(input_path),
        input_sha256=file_sha256(input_path),
        sample_rate=cfg.SAMPLE_RATE,
        n_fft=cfg.N_FFT,
        hop_length=cfg.HOP_LENGTH,
        knob=state.knob,
        precision_step=step,
        filter_strength=state.filter_strength,
        gain=state.gain,
        muted=list(state.muted),
        custom_bands=[list(b) for b in state.custom_bands],
        kept_ratio=kept_ratio,
        rms_in=rms_in,
        rms_out=rms_out,
    )


def state_from_recipe(recipe: Recipe) -> FilterState:
    return FilterState(
        knob=recipe.knob,
        filter_strength=recipe.filter_strength,
        gain=recipe.gain,
        muted=tuple(recipe.muted),
        custom_bands=tuple(tuple(b) for b in recipe.custom_bands),
    )


def save_recipe(path: str, recipe: Recipe) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(recipe), f, indent=2)


def load_recipe(path: str) -> Recipe:
    with open(path, "r", encoding="utf-8") as f:
        return Recipe(**json.load(f))
