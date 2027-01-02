# Model Plan

## Origin of the idea

The original note was to decompose audio into `(frequency, amplitude, phase)`
components, pass them through a neural network, and rebuild the audio. Since
the STFT matrix `Z` is a 2D complex image, a CNN can learn a mask or a new
spectrum from it.

## Three CNN levels discussed

Complex `Z` is split into real input channels for a normal CNN. For stereo,
`[L.real, L.imag, R.real, R.imag]` gives 4 channels.

| Level | Input channels | Output | Rebuild |
|---|---:|---|---|
| 1 Mask CNN | 4 (`real, imag`) | real `M (1, F, T)` | `Y = Z * M`, phase preserved |
| 2 Complex mask CNN | 6 (`logA, cos, sin` x2) | `M_r, M_i` | `Y = Z * (M_r + j M_i)` |
| 3 `(f, A, phase)` NN | 7 (`logA, cos, sin` x2 + `f_norm`) | `A', cos', sin'` x2 | `Z' = A' * (cos' + j sin')` |

Level 3 is the full version of the original `(f, A, phase)` idea, with `cos`
and `sin` instead of raw phase to avoid the `-pi` to `pi` wrap. `f` is a
normalized frequency coordinate channel.

## Bake-off on 2x T4 (Kaggle)

Data: one 344 s Arabic video, Demucs `--two-stems=vocals` as teacher, 100 ms
chunks with 50% overlap, first 80% train and last 20% validation by time. All
models used the same dilated ConvNet backbone, 3,000 steps, batch 16, AdamW
`1e-3` cosine, FP16, about 105 s each.

| Model | SI-SDR gain | Mag L1 | T4 ms/chunk | CPU ms/chunk | Params | Fits controls |
|---|---:|---:|---:|---:|---:|---|
| 0 procedural band + center | -19.004 dB | 1.84121 | 0.76 | 1.49 | 0 | yes |
| 1 Mask CNN | +4.319 dB | 0.25709 | 2.85 | 8.38 | 47,745 | yes |
| 2 Complex mask CNN | +4.124 dB | 0.26019 | 2.81 | 7.59 | 48,354 | partial |
| 3 `(f, A, phase)` NN | -2.625 dB | 0.43972 | 3.18 | 7.89 | 48,774 | no |

A strictly fair A/B with identical loss supervision compared shared mask
against per-channel mask:

| Model | SI-SDR gain | Mag L1 | Mid/side error | Params |
|---|---:|---:|---:|---:|
| 1 shared mask `(1, F, T)` | 4.249 dB | 0.25865 | 0.02539 | 47,745 |
| 4 per-channel mask `(2, F, T)` | 4.337 dB | 0.25849 | 0.02547 | 47,778 |

## Chosen architecture

Level 1, shared Mask CNN, in `dsp/model.py`:

```
conv 4 -> 32, 3x3, dil=1  + BatchNorm + ReLU
conv 32 -> 32, 3x3, dil=2 + BatchNorm + ReLU
conv 32 -> 64, 3x3, dil=4 + BatchNorm + ReLU
conv 64 -> 32, 3x3, dil=2 + BatchNorm + ReLU
conv 32 -> 1, 1x1 -> sigmoid -> M
```

It outputs the exact mask format our engine already uses, keeps phase intact,
and runs live on CPU at 7.75 ms per 100 ms chunk. Model 2 gave no gain over
Model 1, Model 3 was far behind, and per-channel masks gave only 0.088 dB with
slightly worse stereo error. See `docs/ARCHITECTURE.md` for the short summary.

## Untuned baseline caveats

This was an architecture selection test, not a finished model:

- One song only, with Demucs pseudo-labels (the student cannot beat the teacher)
- Validation from the last 20% of the same video, not held-out songs
- 3,000 steps, fixed width 32/64, guessed loss weights and learning rate
- No augmentation, no multi-song or cross-language validation
- No trained weights are shipped yet

Future work, when wanted: export weights from a Kaggle run, add `--model` to
`main.py`, then tune data, capacity, loss, and training time.
