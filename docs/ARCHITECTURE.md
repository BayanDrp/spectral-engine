# Architecture

## Core idea

`spectral-engine` is a spectral audio processing engine. It turns sound into a
complex STFT matrix, applies a precision step and masks, and rebuilds sound with
ISTFT. Sources, transports, and outputs plug around this core.

```
Source (file or YouTube HTTP)
  -> ffmpeg demux and decode
  -> PCM float32 (samples, 2)
  -> ChunkProcessor (100 ms chunks + 1536-sample overlap context)
  -> STFT: Z (2, freq_bins, frames) complex64
  -> Quantize: precision knob
  -> Mask: procedural build_mask OR learned model_mask
  -> apply_mask(Z, M, filter_strength, gain)
  -> ISTFT: filtered PCM
  -> WAV / recipe.json / WebSocket AUDIO + SPECTROGRAM + STATS
  -> browser UI (CONTROL back to server)
```

## Shapes

| Data | Shape | Type |
|---|---|---|
| PCM chunk | `(4410, 2)` | float32 in `[-1, 1]` |
| Overlap tail | `(1536, 2)` | float32, `N_FFT - HOP_LENGTH` |
| Complex spectrum `Z` | `(2, 1025, ~10)` | complex64 |
| Shared mask `M` | `(1, 1025, ~10)` | float32 in `[0, 1]` |
| Filtered chunk | `(4410, 2)` | float32 |

Constants: `SR = 44100`, `N_FFT = 2048`, `HOP_LENGTH = 512`,
`CHUNK_DURATION_MS = 100`. Mono input is upmixed to stereo at decode.

## Three separate controls

- **precision** (`1.00` -> step `0.01`, `1.00001` -> step `0.00001`): amplitude quantization
- **filter_strength** (`0..1`): how strongly the mask is applied
- **gain**: output volume

They are never mixed together. `CONTROL` messages from the browser are
validated by `control/controller.py` and update one in-memory `FilterState`.

## Mask design vs mask application

- `dsp/filter.py` designs `M` from a `COMPONENTS` registry plus `custom_bands`
- `dsp/masks.py` applies `M` to `Z` with `filter_strength` and `gain`

Both procedural masks and the CNN output the same `(1, F, T)` real mask, so the
rest of the engine does not change.

## Live pacing and browser clock

The server emits one 100 ms chunk per 100 ms of wall clock for both file and
live sources. The browser schedules audio up to 0.3 s ahead with
`AudioBufferSourceNode`, and draws each spectrogram column when its audio chunk
is scheduled to play (`ts_ms`). This keeps audio, spectrum, and controls in sync.

WebSocket messages: `AUDIO` (44100 Hz int16 PCM), `SPECTROGRAM` (128 log-spaced
dB bands + `ts_ms`), `STATS`, `CONTROL`. Web Audio handles the device sample
rate conversion.

## Why Model 1 (Mask CNN) was chosen

We tested three CNN architectures on the same data, same 2x T4 budget (3,000
steps each), and compared them against the procedural filter.

| Architecture | Output | SI-SDR gain | Fits our controls |
|---|---|---:|---|
| 0 procedural band + center | `M` hand-coded | -19.004 dB | yes |
| **1 Mask CNN (chosen)** | real `M (1, F, T)` | **+4.319 dB** | **yes** |
| 2 complex mask CNN | `M_r, M_i` | +4.124 dB | partial |
| 3 `(f, A, phase)` NN | `A', cos', sin'` | -2.625 dB | no |

A second fair A/B compared a shared mask against a per-channel mask:

| Architecture | SI-SDR gain | Mid/side error |
|---|---:|---:|
| **shared mask `(1, F, T)`** | 4.249 dB | **0.02539** |
| per-channel mask `(2, F, T)` | 4.337 dB | 0.02547 |

Model 1 won because:
1. Best accuracy among the practical options, and a 23 dB jump over the
   procedural filter.
2. It outputs our existing `(1, F, T)` mask, so precision, strength, gain,
   ISTFT, and recipes work unchanged.
3. Phase stays untouched.
4. Only 47,745 parameters, 2.69 ms per chunk on T4 and 7.75 ms on CPU, fast
   enough to run live without a GPU.
5. Per-channel masks gave no meaningful gain (+0.088 dB) and slightly worse
   stereo image. Direct `(f, A, phase)` prediction was much harder to train.

Honest limits: the CNN was trained as an untuned proof of concept on one 5m44s
Arabic video with Demucs pseudo-labels, for one short run. No trained weights
are shipped yet. `dsp/model.py` contains the chosen architecture, ready for
weights later.
