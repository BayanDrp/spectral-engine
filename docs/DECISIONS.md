# Decisions

Short notes on why the project is built this way.

## Python as the final language

The DSP uses NumPy and SciPy, which call C and Fortran underneath. ffmpeg and
yt-dlp are C and Python tools. A CPU STFT on a 100 ms chunk takes about 2.5 ms,
and the full processing chain takes about 3 to 9 ms. No full rewrite in Rust or
C++ is planned. A native module would only be added if profiling shows a real
bottleneck.

## Filter first, model later

Filters are fast, predictable, and easy to tweak live on this laptop (8 CPU
cores, no GPU). A neural model gives better separation but needs training data,
weights, and more compute. The engine is built so a learned mask plugs into the
same `apply_mask` stage.

## Center padding in STFT

Without left padding, overlapping windows near sample 0 have a near-zero
overlap-add sum. Zeroing coefficients there caused a huge spike (amplitude 221)
at the first samples. Center padding by `N_FFT / 2` on both sides gives every
original sample full window overlap and removes the spike.

## Smooth center mask

`center_mask` originally returned one weight per frame that jumped from 0.0 to
1.0, causing audible flutter on the mid band. It now uses a 9-frame moving
average.

## Component registry instead of if/elif

`dsp/filter.py` uses a `COMPONENTS` table and a `component_mask` function.
Adding a named component is one line in the table, not a new branch in
`build_mask`. `FilterState` also supports `custom_bands` for arbitrary
frequency cuts from the UI.

## Three separate controls

Precision (`1.00` -> `0.01`, `1.00001` -> `0.00001`), `filter_strength`, and
`gain` are independent. Mixing them makes results hard to reason about.

## Decode before transport

YouTube delivers encrypted HTTP or QUIC streams, not raw PCM. ffmpeg demuxes
and decodes to PCM first. UDP is an optional transport for PCM chunks between
two processes or two machines, not a way to read YouTube traffic. Inside one
process, an `asyncio.Queue` is used instead.

## Application deadline, not IP TTL

Packet expiry is a timestamp and deadline at the application level. It is not
the IP hop-count TTL.

## WebSocket and AudioBufferSourceNode

A browser cannot receive raw UDP. A local WebSocket bridge carries `AUDIO`,
`SPECTROGRAM`, `STATS`, and `CONTROL`. Playback uses scheduled
`AudioBufferSourceNode` chunks with a 0.3 s lookahead, and Web Audio handles
device sample-rate conversion. An earlier AudioWorklet ring buffer with manual
resampling caused half-speed playback and was removed.

## Live pacing and playback clock

The server emits one 100 ms chunk per 100 ms of wall clock for both file and
live sources. `SPECTROGRAM` carries `ts_ms`, and the browser draws each column
when its audio chunk is scheduled to play. This keeps audio, spectrum, and
controls in sync.

## Honest naming

HPSS and stereo center extraction are spectral component cuts, not neural stem
separation. They cannot isolate a voice from an instrument in the same
frequency bin. No docs or README claim true vocal removal.

## Reviewer corrections adopted

- Decode to PCM before any transport layer.
- Keep `Z` complex internally, extract amplitude and phase only for display or
  a neural input.
- Keep precision, filter strength, and gain separate.
- Validate `CONTROL` changes in memory, never edit `state.py` from the UI.
- Bridge is its own layer, not part of the DSP loop.
- No continuous raw UDP packet dumps to the browser (debug mode only).
- No guaranteed 10 to 30 ms latency claim, and no WebRTC in early versions.
- Test chunked STFT/ISTFT overlap-add before building the engine.
