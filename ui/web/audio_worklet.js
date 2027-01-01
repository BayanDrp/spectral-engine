const SOURCE_RATE = 44100;
const CHANNELS = 2;

class RingBufferProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = sampleRate * CHANNELS * 4; // 4 seconds
    this.buf = new Float32Array(this.capacity);
    this.read = 0;
    this.write = 0;
    this.count = 0;
    this.prebuffer = Math.floor(sampleRate * 0.25) * CHANNELS;
    this.ready = false;
    this.underruns = 0;
    this.port.onmessage = (e) => {
      if (!e.data || !e.data.pcm) return;
      const pcm = e.data.pcm;
      for (let i = 0; i < pcm.length; i++) {
        if (this.count >= this.capacity - CHANNELS) {
          this.read = (this.read + CHANNELS) % this.capacity;
          this.count -= CHANNELS;
        }
        this.buf[this.write] = pcm[i];
        this.write = (this.write + 1) % this.capacity;
        this.count++;
      }
    };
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
      if (this.count < CHANNELS) {
        for (let c = 0; c < CHANNELS; c++) out[c][i] = 0;
        this.underruns++;
        continue;
      }
      for (let c = 0; c < CHANNELS; c++) {
        out[c][i] = this.buf[this.read];
        this.read = (this.read + 1) % this.capacity;
        this.count--;
      }
    }
    if (this.underruns > 2205) {
      this.port.postMessage({ underruns: this.underruns });
      this.underruns = 0;
    }
    return true;
  }
}

registerProcessor('ring-buffer-processor', RingBufferProcessor);
