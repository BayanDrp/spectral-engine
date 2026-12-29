# spectral-engine

Real-time spectral audio processing engine with component filtering.

Status: V1 in development.

## What it does

Reads audio, converts it to a complex STFT spectrum, applies a precision step
and component masks, and rebuilds audio with ISTFT.

## Architecture

```
Source -> PCM -> STFT -> Quantize -> Masks / Filter -> ISTFT -> Output
```

Planned layers: WebSocket bridge and browser UI, live source, optional UDP
transport.

## Current stage

- [x] Project structure
- [x] Config
- [ ] Stage 0: STFT / ISTFT validation
- [ ] Offline DSP engine
- [ ] Recipe JSON
- [ ] WebSocket bridge and UI
- [ ] Live source
- [ ] UDP transport (v2)

## Settings

```
N_FFT = 2048
HOP_LENGTH = 512
SAMPLE_RATE = 44100
```

Precision knob:

- `1.00` -> step `0.01`
- `1.00001` -> step `0.00001`

## Limitations

This is spectral component filtering, not neural stem separation. HPSS and
stereo center extraction do not isolate vocals reliably.

## Install

```
pip install -r requirements.txt
```

## Usage

Usage will be documented when the V1 engine is ready.

## License

MIT. See [LICENSE](LICENSE).
