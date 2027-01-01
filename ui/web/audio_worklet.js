class RingBufferProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.channels = 2;
    this.capacity = sampleRate * this.channels * 2; // 2 seconds
    this.buf = new Float32Array(this.capacity);
    this.read = 0;
    this.write = 0;
    this.underruns = 0;
    this.port.onmessage = (e) => {
      if (!e.data || !e.data.pcm) return;
      const pcm = e.data.pcm;
      for (let i = 0; i < pcm.length; i++) {
        this.buf[this.write] = pcm[i];
        this.write = (this.write + 1) % this.capacity;
        if (this.write === this.read) {
          this.read = (this.read + 1) % this.capacity;
        }
      }
    };
  }

  process(inputs, outputs) {
    const out = outputs[0];
    const frames = out[0].length;
    const ch = Math.min(out.length, this.channels);
    for (let i = 0; i < frames; i++) {
      for (let c = 0; c < ch; c++) {
        if (this.read === this.write) {
          out[c][i] = 0;
          this.underruns++;
          break;
        }
        out[c][i] = this.buf[this.read];
        this.read = (this.read + 1) % this.capacity;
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
