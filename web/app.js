// UI for the demo: drawing grid, classify/clear, samples. All maths is in model.js.
import { loadModel, classify, formatFixed1, toGrid } from './model.js';

const N = 19;
const COLORS = {
  plate: '#0B4F8F',
  line: '#2A66A1',
  ink: '#FFFFFF',
  cursor: '#F5B800',
};

const $ = (id) => document.getElementById(id);
const canvas = $('board');
const ctx = canvas.getContext('2d');
const ui = {
  drawBtn: $('tool-draw'),
  eraseBtn: $('tool-erase'),
  clearBtn: $('clear'),
  classifyBtn: $('classify'),
  cursorStatus: $('cursor-status'),
  status: $('result-status'),
  result: document.querySelector('.result'),
  empty: $('result-empty'),
  body: $('result-body'),
  name: $('result-name'),
  image: $('result-image'),
  confidence: $('result-confidence'),
  similarity: $('result-similarity'),
  note: $('result-note'),
  probs: $('probs'),
  samples: $('samples'),
};

const grid = new Uint8Array(N * N); // 1 = ink, row-major, like DrawApp.grid
const state = {
  model: null,
  tool: 'draw',
  cursor: { r: 9, c: 9 },
  showCursor: false,
  stroke: null,
  sample: null, // sample currently loaded and not yet edited
  hasResult: false,
};

// ── Board rendering ─────────────────────────────────────────────────────────

function render() {
  const size = canvas.width;
  const edge = (i) => Math.round((i * size) / N);
  ctx.fillStyle = COLORS.plate;
  ctx.fillRect(0, 0, size, size);

  ctx.fillStyle = COLORS.ink;
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      if (grid[r * N + c]) ctx.fillRect(edge(c), edge(r), edge(c + 1) - edge(c), edge(r + 1) - edge(r));
    }
  }

  const line = Math.max(1, Math.round(size / 456));
  ctx.fillStyle = COLORS.line;
  for (let i = 1; i < N; i++) {
    ctx.fillRect(edge(i) - (line >> 1), 0, line, size);
    ctx.fillRect(0, edge(i) - (line >> 1), size, line);
  }

  if (state.showCursor) {
    const { r, c } = state.cursor;
    const w = Math.max(2, Math.round(size / 150));
    ctx.strokeStyle = COLORS.cursor;
    ctx.lineWidth = w;
    ctx.strokeRect(edge(c) + w / 2, edge(r) + w / 2, edge(c + 1) - edge(c) - w, edge(r + 1) - edge(r) - w);
  }
}

function fitCanvas() {
  const px = Math.round(canvas.getBoundingClientRect().width * (window.devicePixelRatio || 1));
  if (px > 0 && canvas.width !== px) {
    canvas.width = px;
    canvas.height = px;
  }
  render();
}
new ResizeObserver(fitCanvas).observe(canvas);

// ── Editing ─────────────────────────────────────────────────────────────────

function setCell(r, c, value) {
  if (r < 0 || r >= N || c < 0 || c >= N || grid[r * N + c] === value) return false;
  grid[r * N + c] = value;
  return true;
}

function gridChanged() {
  state.sample = null;
  if (state.hasResult) markStale();
  render();
}

function cellAt(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    r: Math.floor(((e.clientY - rect.top) / rect.height) * N),
    c: Math.floor(((e.clientX - rect.left) / rect.width) * N),
  };
}

// Paint every cell on the straight line between two cells (Bresenham), so a
// fast drag leaves no gaps.
function paintLine(from, to, value) {
  let { r, c } = from;
  const dr = Math.abs(to.r - r);
  const dc = Math.abs(to.c - c);
  const sr = r < to.r ? 1 : -1;
  const sc = c < to.c ? 1 : -1;
  let err = dc - dr;
  let changed = false;
  for (;;) {
    changed = setCell(r, c, value) || changed;
    if (r === to.r && c === to.c) break;
    const e2 = 2 * err;
    if (e2 > -dr) { err -= dr; c += sc; }
    if (e2 < dc) { err += dc; r += sr; }
  }
  return changed;
}

canvas.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 && e.button !== 2) return;
  e.preventDefault();
  state.showCursor = false;
  canvas.setPointerCapture(e.pointerId);
  const value = e.button === 2 || state.tool === 'erase' ? 0 : 1;
  const cell = cellAt(e);
  state.stroke = { id: e.pointerId, value, last: cell };
  if (paintLine(cell, cell, value)) gridChanged();
  else render();
});

canvas.addEventListener('pointermove', (e) => {
  const s = state.stroke;
  if (!s || e.pointerId !== s.id) return;
  const cell = cellAt(e);
  if (cell.r === s.last.r && cell.c === s.last.c) return;
  const changed = paintLine(s.last, cell, s.value);
  s.last = cell;
  if (changed) gridChanged();
});

const endStroke = (e) => {
  if (state.stroke && e.pointerId === state.stroke.id) state.stroke = null;
};
canvas.addEventListener('pointerup', endStroke);
canvas.addEventListener('pointercancel', endStroke);
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

// Keyboard: arrows move a cursor, Space or Enter paints with the selected tool.
canvas.addEventListener('keydown', (e) => {
  const moves = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
  const { cursor } = state;
  if (moves[e.key]) {
    const [dr, dc] = moves[e.key];
    cursor.r = Math.min(N - 1, Math.max(0, cursor.r + dr));
    cursor.c = Math.min(N - 1, Math.max(0, cursor.c + dc));
  } else if (e.key === ' ' || e.key === 'Enter') {
    if (setCell(cursor.r, cursor.c, state.tool === 'erase' ? 0 : 1)) gridChanged();
  } else {
    return;
  }
  e.preventDefault();
  state.showCursor = true;
  render();
  const filled = grid[cursor.r * N + cursor.c] ? 'ink' : 'empty';
  ui.cursorStatus.textContent = `Row ${cursor.r + 1}, column ${cursor.c + 1}, ${filled}`;
});

canvas.addEventListener('focus', () => {
  state.showCursor = canvas.matches(':focus-visible');
  render();
});
canvas.addEventListener('blur', () => {
  state.showCursor = false;
  render();
});

// ── Tools and buttons ───────────────────────────────────────────────────────

function setTool(tool) {
  state.tool = tool;
  ui.drawBtn.setAttribute('aria-pressed', String(tool === 'draw'));
  ui.eraseBtn.setAttribute('aria-pressed', String(tool === 'erase'));
}
ui.drawBtn.addEventListener('click', () => setTool('draw'));
ui.eraseBtn.addEventListener('click', () => setTool('erase'));

ui.clearBtn.addEventListener('click', () => {
  grid.fill(0);
  state.sample = null;
  state.hasResult = false;
  render();
  showEmpty('Draw a sign, then choose Classify.');
});

ui.classifyBtn.addEventListener('click', () => {
  runClassify();
  reveal(ui.result); // on phones the result sits below the grid
});

// Scroll an element into view if most of the screen doesn't show it.
function reveal(el) {
  const { top } = el.getBoundingClientRect();
  if (top >= 0 && top < window.innerHeight * 0.6) return;
  const smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  el.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'start' });
}

// ── Results ─────────────────────────────────────────────────────────────────

function showEmpty(message) {
  ui.result.dataset.state = 'empty';
  ui.empty.textContent = message;
  ui.empty.hidden = false;
  ui.status.textContent = message;
  ui.body.hidden = true;
}

function markStale() {
  ui.result.dataset.state = 'stale';
  ui.note.textContent = 'The drawing has changed. Choose Classify to update the prediction.';
  ui.note.hidden = false;
}

function runClassify() {
  if (!state.model) return;
  const res = classify(grid, state.model);
  state.hasResult = true;

  ui.name.textContent = res.name;
  ui.image.src = res.image;
  ui.image.alt = `Reference drawing of the sign “${res.name}”`;
  ui.confidence.textContent = res.confidenceText;
  ui.similarity.textContent = res.similarityText;

  const order = res.probabilities.map((p, i) => i).sort((a, b) => res.probabilities[b] - res.probabilities[a]);
  ui.probs.replaceChildren(...order.map((i) => {
    const p = res.probabilities[i];
    const li = document.createElement('li');
    li.className = i === res.index ? 'prob is-top' : 'prob';
    const name = document.createElement('span');
    name.className = 'prob__name';
    name.textContent = state.model.names[i];
    const bar = document.createElement('span');
    bar.className = 'prob__bar';
    bar.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('span');
    fill.style.width = `${(p * 100).toFixed(2)}%`;
    bar.append(fill);
    const value = document.createElement('span');
    value.className = 'prob__value';
    value.textContent = `${formatFixed1(p * 100)}%`;
    li.append(name, bar, value);
    return li;
  }));

  let note = '';
  if (state.sample) {
    const label = state.model.names[state.sample.label];
    note = res.index === state.sample.label
      ? `Sample ${state.sample.file} is labelled “${label}”. The model agrees.`
      : `Sample ${state.sample.file} is labelled “${label}”. The model gets this one wrong.`;
  } else if (!grid.some(Boolean)) {
    note = 'The grid is empty, so this guess comes from the network’s biases alone.';
  }
  ui.note.textContent = note;
  ui.note.hidden = !note;

  ui.status.textContent = `Prediction: ${res.name}. Confidence ${res.confidenceText}. `
    + `Similarity to the reference ${res.similarityText}. ${note}`;
  ui.result.dataset.state = 'result';
  ui.empty.hidden = true;
  ui.body.hidden = false;
}

// ── Samples ─────────────────────────────────────────────────────────────────

function thumbnail(cells) {
  const c = document.createElement('canvas');
  c.width = N;
  c.height = N;
  c.className = 'sample__img';
  const img = c.getContext('2d').createImageData(N, N);
  cells.forEach((v, i) => {
    const [r, g, b] = v ? [255, 255, 255] : [11, 79, 143];
    img.data.set([r, g, b, 255], i * 4);
  });
  c.getContext('2d').putImageData(img, 0, 0);
  c.setAttribute('aria-hidden', 'true');
  return c;
}

async function loadSamples(names) {
  const res = await fetch(new URL('./examples.json', import.meta.url));
  if (!res.ok) throw new Error(`examples.json: HTTP ${res.status}`);
  const { examples } = await res.json();
  ui.samples.replaceChildren(...examples.map((ex) => {
    const cells = toGrid(ex.grid, N, N);
    const li = document.createElement('li');
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sample';
    const label = document.createElement('span');
    label.className = 'sample__label';
    const hidden = document.createElement('span');
    hidden.className = 'visually-hidden';
    hidden.textContent = 'Load sample: ';
    label.append(hidden, names[ex.label]);
    btn.append(thumbnail(cells), label);
    btn.addEventListener('click', () => {
      grid.set(cells);
      render();
      state.sample = ex;
      runClassify();
      reveal(document.querySelector('.workbench'));
    });
    li.append(btn);
    return li;
  }));
}

// ── Start ───────────────────────────────────────────────────────────────────

fitCanvas();
loadModel()
  .then((model) => {
    state.model = model;
    ui.classifyBtn.disabled = false;
    showEmpty('Draw a sign, then choose Classify.');
    return loadSamples(model.names);
  })
  .catch((err) => {
    console.error(err);
    if (!state.model) {
      showEmpty('The model file (model.json) could not be loaded. Check your connection and reload the page.');
    } else {
      ui.samples.closest('section').hidden = true;
    }
  });
