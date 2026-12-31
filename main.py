import argparse
from pathlib import Path
import numpy as np

from config import CONFIG
from state import FilterState
from control.filter_state import validate_state
from source.pcm import load as load_pcm
from dsp.stft import stft_channels
from dsp.quantize import precision_step, quantize_spectrum
from dsp.filter import build_mask
from dsp.masks import apply_mask
from dsp.istft import istft_channels
from output.audio import save_wav
from output.recipe import load_recipe, make_recipe, save_recipe, state_from_recipe


def process(pcm: np.ndarray, cfg, state: FilterState) -> tuple[np.ndarray, dict]:
    validate_state(state)
    Z = stft_channels(pcm, cfg)
    Z = quantize_spectrum(Z, cfg, state.knob)
    M = build_mask(Z, cfg, state)
    Y = apply_mask(Z, M, state.filter_strength, state.gain)
    out = istft_channels(Y, cfg, length=len(pcm))
    stats = {
        "step": precision_step(state.knob),
        "kept_ratio": float(np.count_nonzero(Y) / Y.size) if Y.size else 0.0,
        "rms_in": float(np.sqrt(np.mean(pcm ** 2))),
        "rms_out": float(np.sqrt(np.mean(out ** 2))),
    }
    return out, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Spectral audio component filter")
    parser.add_argument("--input", required=True, help="input audio or video file")
    parser.add_argument("--output", help="filtered WAV output path")
    parser.add_argument("--knob", default="1.00001", help="precision knob, e.g. 1.00 or 1.00001")
    parser.add_argument("--mute", nargs="*", default=[], help="components to mute")
    parser.add_argument("--band", action="append", default=[], help="custom cut low:high in Hz")
    parser.add_argument("--strength", type=float, default=1.0, help="filter strength [0, 1]")
    parser.add_argument("--gain", type=float, default=1.0, help="output gain")
    parser.add_argument("--recipe", help="load FilterState from recipe.json")
    parser.add_argument("--recipe-out", help="save recipe.json path")
    args = parser.parse_args()

    cfg = CONFIG
    if args.recipe:
        state = state_from_recipe(load_recipe(args.recipe))
    else:
        custom_bands = tuple(tuple(float(v) for v in b.split(":")) for b in args.band)
        state = validate_state(FilterState(
            knob=args.knob,
            filter_strength=args.strength,
            gain=args.gain,
            muted=tuple(args.mute),
            custom_bands=custom_bands,
        ))

    pcm = load_pcm(args.input, cfg)
    out, stats = process(pcm, cfg, state)

    out_path = args.output or str(Path(args.input).with_name("filtered.wav"))
    recipe_path = args.recipe_out or str(Path(out_path).with_suffix(".recipe.json"))

    save_wav(out_path, out, cfg.SAMPLE_RATE)
    recipe = make_recipe(
        args.input, cfg, state,
        stats["step"], stats["kept_ratio"], stats["rms_in"], stats["rms_out"],
    )
    save_recipe(recipe_path, recipe)
    print(f"saved {out_path}")
    print(f"saved {recipe_path} (kept {stats['kept_ratio']:.2%})")


if __name__ == "__main__":
    main()
