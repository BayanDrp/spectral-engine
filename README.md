# spectral-engine

Real-time spectral audio processing engine with component filtering.

## What it does

Reads audio, converts it to a complex STFT spectrum, applies a precision step
and component masks, and rebuilds audio with ISTFT. Supports whole-file
processing and streaming in 100 ms chunks.

## Architecture

```
Source -> PCM -> STFT -> Quantize -> Masks / Filter -> ISTFT -> Output
```

The model branch is separate and shares only STFT and ISTFT:

```
Z -> [procedural build_mask OR model_mask] -> apply_mask -> ISTFT
```

## Status

- [x] Project structure and config
- [x] Stage 0: STFT / ISTFT validation and chunk overlap-add
- [x] Stage 1: offline DSP engine, precision knob, component registry, custom bands
- [x] Recipe JSON save and load
- [x] CLI with WAV output and recipe replay
- [x] Model 1 Mask CNN architecture (untrained weights included separately)
- [x] Stage 2: ChunkProcessor for 100 ms streaming chunks
- [x] WebSocket bridge and browser UI
- [x] Live source (yt-dlp / ffmpeg)
- [ ] Optional UDP transport (v2)
- [ ] Trained model weights (v2)

## Install

```
pip install -r requirements.txt
```

Requires `ffmpeg` on PATH.

## Usage

Basic filter:

```
python3 main.py --input song.mp3 --knob 1.00 --mute bass --output filtered.wav
```

Multiple components and custom frequency cuts:

```
python3 main.py --input song.wav --mute bass vocal --band 100:200 --output cut.wav
```

Separate controls:

```
python3 main.py --input song.wav --mute bass --strength 0.5 --gain 1.2 --output soft.wav
```

Rebuild from a recipe:

```
python3 main.py --input song.wav --recipe filtered.recipe.json --output rebuilt.wav
```

Available `--mute` components: `bass`, `highs`, `vocal`, `drums`, `melody`.

## Settings

```
N_FFT = 2048
HOP_LENGTH = 512
SAMPLE_RATE = 44100
CHANNELS = 2
CHUNK_DURATION_MS = 100
```

Precision knob (quantization step, separate from filter strength and gain):

- `1.00` -> step `0.01`
- `1.00001` -> step `0.00001`

Mono input is upmixed to stereo at decode. The internal engine stays stereo.

## Streaming

```
from dsp.chunk import ChunkProcessor
from state import FilterState

proc = ChunkProcessor(state=FilterState(muted=("bass",), knob="1.00"))
for chunk in pcm_chunks:        # each (4410, 2), 100 ms
    filtered = proc.process(chunk)
```

## Browser UI

Serve a file in real time with the WebSocket bridge and browser controls:

```
python3 main.py --serve --input song.mp3
```

Stream a YouTube URL live (resolves with `yt-dlp`, decodes with `ffmpeg`, no
pre-download):

```
python3 main.py --live 'https://www.youtube.com/watch?v=...'
```

Open `http://127.0.0.1:8766` in a browser and click **Enable audio**.

Messages: `AUDIO` (44100 Hz int16 PCM chunks), `SPECTROGRAM` (128 log-spaced dB
bands), `STATS` (processing time), and `CONTROL` (FilterState changes from the UI).
Browser playback uses scheduled `AudioBufferSourceNode` chunks, with Web Audio
handling any output device sample-rate conversion.

## Tests

```
make test
```

## Limitations

This is spectral component filtering, not neural stem separation. HPSS and
stereo center extraction do not isolate vocals reliably. The Mask CNN in
`dsp/model.py` is the architecture selected by a Kaggle bake-off, but no
trained weights are shipped yet.

## Documentation

- [Architecture and model choice](docs/ARCHITECTURE.md)
- [Decisions](docs/DECISIONS.md)
- [Model plan](docs/MODEL_PLAN.md)

## License

MIT. See [LICENSE](LICENSE).
