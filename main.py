import argparse
import asyncio
import time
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
from control.controller import Controller
from dsp.chunk import ChunkProcessor
from bridge.ws_server import BridgeServer, start_ui_server
from bridge.serializers import audio_message, spectrogram_message, stats_message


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


async def serve_stream(input_path: str, cfg, state: FilterState, host: str, port: int, ui_port: int) -> None:
    controller = Controller(validate_state(state))
    bridge = BridgeServer(host, port, controller)
    ui_dir = str(Path(__file__).resolve().parent / "ui" / "web")
    httpd = start_ui_server(ui_dir, ui_port)
    await bridge.start()
    print(f"UI: http://{host}:{ui_port}")
    print(f"WS: ws://{host}:{port}")
    try:
        pcm = load_pcm(input_path, cfg)
        proc = ChunkProcessor(cfg=cfg, state=controller.state)
        t_start = time.perf_counter()
        idx = 0
        for start in range(0, len(pcm), cfg.chunk_frames):
            chunk = pcm[start:start + cfg.chunk_frames]
            if len(chunk) < proc.overlap:
                break
            proc.set_state(controller.state)
            t0 = time.perf_counter()
            filtered = proc.process(chunk)
            proc_ms = (time.perf_counter() - t0) * 1000
            ts_ms = idx * cfg.CHUNK_DURATION_MS
            await bridge.broadcast(audio_message(
                filtered, ts_ms, cfg.SAMPLE_RATE, bridge.sample_rate
            ))
            await bridge.broadcast(spectrogram_message(filtered, cfg))
            await bridge.broadcast(stats_message(proc_ms, idx, ts_ms, len(bridge.clients)))
            idx += 1
            delay = idx * (cfg.CHUNK_DURATION_MS / 1000.0) - (time.perf_counter() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
    finally:
        await bridge.close()
        httpd.shutdown()
        httpd.server_close()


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
    parser.add_argument("--serve", action="store_true", help="stream over WebSocket with browser UI")
    parser.add_argument("--host", default=CONFIG.WS_HOST)
    parser.add_argument("--port", type=int, default=CONFIG.WS_PORT)
    parser.add_argument("--ui-port", type=int, default=CONFIG.WS_PORT + 1)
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

    if args.serve:
        asyncio.run(serve_stream(args.input, cfg, state, args.host, args.port, args.ui_port))
        return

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
