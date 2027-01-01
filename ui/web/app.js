const WS_PORT = 8765;
const SAMPLE_RATE = 44100;
const SPEC_BANDS = 128;

let ws = null;
let ctx = null;
let nextTime = 0;
let knob = '1.00001';
let muted = new Set();
let customBands = [];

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
}

function playChunk(bytes) {
  if (!ctx) return;
  const ints = new Int16Array(bytes.buffer);
  const frames = ints.length / 2;
  const buf = ctx.createBuffer(2, frames, SAMPLE_RATE);
  const L = buf.getChannelData(0);
  const R = buf.getChannelData(1);
  for (let i = 0; i < frames; i++) {
    L[i] = ints[2 * i] / 32767.0;
    R[i] = ints[2 * i + 1] / 32767.0;
  }
  nextTime = Math.max(nextTime, ctx.currentTime + 0.05);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start(nextTime);
  nextTime += buf.duration;
}

function handleMessage(data) {
  switch (data.type) {
    case 'AUDIO':
      playChunk(b64ToBytes(data.pcm16));
      break;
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

toggleBtn.onclick = () => {
  if (ctx) return;
  ctx = new AudioContext();
  nextTime = ctx.currentTime + 0.2;
  statusEl.textContent = `streaming (context ${ctx.sampleRate} Hz)`;
  toggleBtn.textContent = `audio enabled (context ${ctx.sampleRate} Hz)`;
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
