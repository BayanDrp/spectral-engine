const WS_PORT = 8765;
const SAMPLE_RATE = 44100;
const SPEC_BANDS = 128;

let ws = null;
let ctx = null;
let worklet = null;
let knob = '1.00001';
let muted = new Set();
let customBands = [];
let specX = 0;

const statusEl = document.getElementById('status');
const statsEl = document.getElementById('stats');
const toggleBtn = document.getElementById('audio-toggle');
const canvas = document.getElementById('spectrogram');
const g = canvas.getContext('2d');
g.fillStyle = '#0d1115';
g.fillRect(0, 0, canvas.width, canvas.height);

function b64ToBytes(text) {
  const raw = atob(text);
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

function sendControl() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: 'CONTROL',
    state: {
      knob,
      filter_strength: parseFloat(document.getElementById('strength').value),
      gain: parseFloat(document.getElementById('gain').value),
      muted: Array.from(muted),
      custom_bands: customBands,
    },
  }));
}

function drawSpectrogram(bytes) {
  const colW = 2;
  g.drawImage(canvas, -colW, 0);
  g.fillStyle = '#0d1115';
  g.fillRect(canvas.width - colW, 0, colW, canvas.height);
  for (let i = 0; i < SPEC_BANDS; i++) {
    const v = bytes[i] / 255;
    const y = canvas.height - 1 - Math.floor((i / SPEC_BANDS) * canvas.height);
    const r = Math.floor(Math.min(255, v * 320));
    const gg = Math.floor(Math.min(255, Math.max(0, (v - 0.25) * 340)));
    const b = Math.floor(Math.min(255, Math.max(0, (v - 0.7) * 600)));
    g.fillStyle = `rgb(${r},${gg},${b})`;
    g.fillRect(canvas.width - colW, y, colW, Math.ceil(canvas.height / SPEC_BANDS) + 1);
  }
  specX++;
}

function handleMessage(data) {
  switch (data.type) {
    case 'AUDIO': {
      if (worklet) {
        const bytes = b64ToBytes(data.pcm16);
        const ints = new Int16Array(bytes.buffer);
        const pcm = new Float32Array(ints.length);
        for (let i = 0; i < ints.length; i++) pcm[i] = ints[i] / 32767.0;
        worklet.port.postMessage({ pcm }, [pcm.buffer]);
      }
      break;
    }
    case 'SPECTROGRAM':
      drawSpectrogram(b64ToBytes(data.data));
      break;
    case 'STATS':
      statsEl.textContent = `chunk ${data.chunk} | ${data.proc_ms} ms | clients ${data.clients}`;
      break;
    case 'STATE':
      statusEl.textContent = 'state applied';
      break;
    case 'ERROR':
      statusEl.textContent = `error: ${data.message}`;
      break;
  }
}

function connect() {
  ws = new WebSocket(`ws://${location.hostname}:${WS_PORT}`);
  ws.onopen = () => {
    statusEl.textContent = 'connected';
    toggleBtn.disabled = false;
    sendControl();
  };
  ws.onclose = () => {
    statusEl.textContent = 'disconnected';
    toggleBtn.disabled = true;
  };
  ws.onmessage = (e) => {
    try { handleMessage(JSON.parse(e.data)); }
    catch (err) { statusEl.textContent = `bad message: ${err}`; }
  };
}

toggleBtn.onclick = async () => {
  if (ctx) return;
  ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  await ctx.audioWorklet.addModule('audio_worklet.js');
  worklet = new AudioWorkletNode(ctx, 'ring-buffer-processor');
  worklet.port.onmessage = (e) => {
    if (e.data && e.data.ready) {
      statusEl.textContent = `streaming (context ${e.data.ctx_rate} Hz)`;
    }
    if (e.data && e.data.underruns) {
      statsEl.textContent += ` | underruns ${e.data.underruns}`;
    }
  };
  worklet.connect(ctx.destination);
  toggleBtn.textContent = `buffering (context ${ctx.sampleRate} Hz)`;
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: 'CLIENT_INFO', sample_rate: ctx.sampleRate }));
  }
  toggleBtn.disabled = true;
};

document.querySelectorAll('.knob').forEach((btn) => {
  btn.onclick = () => {
    knob = btn.dataset.knob;
    document.querySelectorAll('.knob').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    sendControl();
  };
});

document.querySelectorAll('.mute').forEach((btn) => {
  btn.onclick = () => {
    const name = btn.dataset.name;
    if (muted.has(name)) { muted.delete(name); btn.classList.remove('active'); }
    else { muted.add(name); btn.classList.add('active'); }
    sendControl();
  };
});

document.getElementById('strength').oninput = (e) => {
  document.getElementById('strength-val').textContent = parseFloat(e.target.value).toFixed(2);
  sendControl();
};
document.getElementById('gain').oninput = (e) => {
  document.getElementById('gain-val').textContent = parseFloat(e.target.value).toFixed(2);
  sendControl();
};

function renderBands() {
  document.getElementById('bands').textContent = customBands.length
    ? 'cuts: ' + customBands.map((b) => `${b[0]}-${b[1]} Hz`).join(', ')
    : '';
}
document.getElementById('band-add').onclick = () => {
  const low = parseFloat(document.getElementById('band-low').value);
  const high = parseFloat(document.getElementById('band-high').value);
  if (!(low >= 0 && high > low && high <= 22050)) {
    statusEl.textContent = 'invalid band range';
    return;
  }
  customBands.push([low, high]);
  renderBands();
  sendControl();
};
document.getElementById('band-clear').onclick = () => {
  customBands = [];
  renderBands();
  sendControl();
};

connect();
