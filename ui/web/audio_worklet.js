const SOURCE_RATE = 44100;
const CHANNELS = 2;

class RingBufferProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = SOURCE_RATE * CHANNELS * 4; // 4 seconds of source PCM
    this.buf = new Float32Array(this.capacity);
    this.write = 0;         // integer interleaved index
    this.read = 0;          // float interleaved index
    this.count = 0;         // unread floats
    this.step = 2.0 * SOURCE_RATE / sampleRate; // source floats per output frame
    this.prebuffer = Math.floor(SOURCE_RATE * 0.25) * CHANNELS;
    this.ready = false;
    this.underruns = 0;
    this.port.onmessage = (e) => {
      if (!e.data || !e.data.pcm) return;
      const pcm = e.data.pcm;
      for (let i = 0; i < pcm.length; i++) {
        if (this.count >= this.capacity - 2) {
          this.read = (this.read + 1) % this.capacity;
          this.count--;
        }
        this.buf[this.write] = pcm[i];
        this.write = (this.write + 1) % this.capacity;
        this.count++;
      }
    };
  }

  sampleAt(pos, ch) {
    const i0 = ((Math.floor(pos) + ch) % this.capacity + this.capacity) % this.capacity;
    const i1 = (i0 + 1) % this.capacity;
    const frac = pos - Math.floor(pos);
    return this.buf[i0] + (this.buf[i1] - this.buf[i0]) * frac;
  }

  process(inputs, outputs) {
    const out = outputs[0];
    const frames = out[0].length;
    if (!this.ready) {
      if (this.count < this.prebuffer) {
        for (let c = 0; c < CHANNELS; c++) out[c].fill(0);
        return true;
      }
      this.ready = true;
      this.port.postMessage({ ready: true, ctx_rate: sampleRate });
    }
    for (let i = 0; i < frames; i++) {
      if (this.count < this.step + 2) {
        for (let c = 0; c < CHANNELS; c++) out[c][i] = 0;
        this.underruns++;
        continue;
      }
      for (let c = 0; c < CHANNELS; c++) {
        out[c][i] = this.sampleAt(this.read, c);
      }
      this.read = (this.read + this.step) % this.capacity;
      this.count -= this.step;
    }
    if (this.underruns > 2205) {
      this.port.postMessage({ underruns: this.underruns });
      this.underruns = 0;
    }
    return true;
  }
}

registerProcessor('ring-buffer-processor', RingBufferProcessor);
