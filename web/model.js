// Inference for the traffic-sign CNN, ported line by line from cnn.py and
// draw_and_classify.py. Pure functions, no DOM: runs in browsers and in Node
// (ES module). Weights come from model.json (written by tools/export_model.py).
//
// Numeric notes, so results match NumPy:
//  - Layers 0 and 1 only add 0/1 pixels times 0/1 kernel weights, so every
//    value is a small integer and exact in any float format.
//  - cnn.py divides float32 features by float32 feat_max in float32; we do the
//    same with Math.fround (exact, since a double quotient of two float32
//    values rounds to the correctly rounded float32 quotient).
//  - W1 and W2 are float64 in parameter.npz, so the FC layers and softmax run
//    in float64 in NumPy too. Only summation order can differ (~1e-16).

/**
 * Turn the parsed model.json into typed arrays and check its shapes.
 * @param {object} json
 */
export function parseModel(json) {
  const [rows, cols] = json.img_size;
  const k0 = json.kernels_l0;
  const k1 = json.kernels_l1;
  const nChannels = k0.length;
  const nFeatures = k1[0].length;
  const { W1, b1, W2, b2 } = json.fc;
  const hidden = W1.length;
  const classes = W2.length;

  const check = (ok, what) => {
    if (!ok) throw new Error(`model.json: unexpected shape for ${what}`);
  };
  check(k1.length === nChannels, 'kernels_l1');
  check(json.feat_max.length === nFeatures, 'feat_max');
  check(W1.every((r) => r.length === nFeatures) && b1.length === hidden, 'W1/b1');
  check(W2.every((r) => r.length === hidden) && b2.length === classes, 'W2/b2');
  check(json.sign_names.length === classes && json.base_grids.length === classes, 'signs');

  return {
    rows,
    cols,
    names: json.sign_names.slice(),
    images: json.sign_images.slice(),
    sourceSha256: json.source_sha256,
    l0Stride: json.layer0.conv_stride,
    poolSize: json.layer0.pool_size,
    poolStride: json.layer0.pool_stride,
    l1Stride: json.layer1.conv_stride,
    kernelsL0: k0.map((k) => ({ size: k.length, data: Float64Array.from(k.flat()) })),
    kernelsL1: k1.map((perChannel) =>
      perChannel.map((k) => ({ size: k.length, data: Float64Array.from(k.flat()) })),
    ),
    featMax: Float64Array.from(json.feat_max, Math.fround),
    W1: Float64Array.from(W1.flat()),
    b1: Float64Array.from(b1),
    W2: Float64Array.from(W2.flat()),
    b2: Float64Array.from(b2),
    nFeatures,
    hidden,
    classes,
    baseGrids: json.base_grids.map((g) => toGrid(g, rows, cols)),
  };
}

/** Browser helper: fetch and parse model.json (defaults to the file next to this module). */
export async function loadModel(url = new URL('./model.json', import.meta.url)) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status})`);
  return parseModel(await res.json());
}

/**
 * Accept a grid as a flat array of 0/1 (row-major), an array of rows, or an
 * array of '0'/'1' strings; return a flat Uint8Array of 0/1.
 */
export function toGrid(input, rows = 19, cols = 19) {
  const flat = typeof input[0] === 'string'
    ? input.flatMap((row) => [...row].map((ch) => (ch === '1' ? 1 : 0)))
    : Array.isArray(input[0]) ? input.flat() : Array.from(input);
  if (flat.length !== rows * cols) {
    throw new Error(`grid must have ${rows * cols} cells, got ${flat.length}`);
  }
  return Uint8Array.from(flat, (v) => (v ? 1 : 0));
}

// ── CNN layers (cnn.py sections 3–6) ────────────────────────────────────────

function conv2d(img, h, w, kernel, stride) {
  const f = kernel.size;
  const hOut = Math.floor((h - f) / stride) + 1;
  const wOut = Math.floor((w - f) / stride) + 1;
  const out = new Float64Array(hOut * wOut);
  for (let r = 0; r < hOut; r++) {
    for (let c = 0; c < wOut; c++) {
      let sum = 0;
      for (let i = 0; i < f; i++) {
        for (let j = 0; j < f; j++) {
          sum += img[(r * stride + i) * w + (c * stride + j)] * kernel.data[i * f + j];
        }
      }
      out[r * wOut + c] = sum;
    }
  }
  return { data: out, h: hOut, w: wOut };
}

function relu(map) {
  for (let i = 0; i < map.data.length; i++) map.data[i] = Math.max(0, map.data[i]);
  return map;
}

function maxpool2d(map, size, stride) {
  const hOut = Math.floor((map.h - size) / stride) + 1;
  const wOut = Math.floor((map.w - size) / stride) + 1;
  const out = new Float64Array(hOut * wOut);
  for (let r = 0; r < hOut; r++) {
    for (let c = 0; c < wOut; c++) {
      let m = -Infinity;
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) {
          m = Math.max(m, map.data[(r * stride + i) * map.w + (c * stride + j)]);
        }
      }
      out[r * wOut + c] = m;
    }
  }
  return { data: out, h: hOut, w: wOut };
}

/** Layer 0: conv (5×5, stride 2) → ReLU → max-pool (2×2, stride 2) for each kernel. */
function layer0(grid, model) {
  return model.kernelsL0.map((k) => {
    const fm = relu(conv2d(grid, model.rows, model.cols, k, model.l0Stride));
    return maxpool2d(fm, model.poolSize, model.poolStride);
  });
}

/** Layer 1: quadrant kernels summed into 2×2 maps, then a global max per feature. */
function layer1(basic, model) {
  const n = model.nFeatures;
  const composite = Array.from({ length: n }, () => new Float64Array(4)); // (n, 2, 2)
  for (let i = 0; i < model.kernelsL1.length; i++) {
    for (let j = 0; j < n; j++) {
      const fm = relu(conv2d(basic[i].data, basic[i].h, basic[i].w, model.kernelsL1[i][j], model.l1Stride));
      // cnn.py pads smaller outputs into the top-left of the 2×2 map.
      for (let r = 0; r < Math.min(fm.h, 2); r++) {
        for (let c = 0; c < Math.min(fm.w, 2); c++) composite[j][r * 2 + c] += fm.data[r * fm.w + c];
      }
    }
  }
  return Float64Array.from(composite, (m) => Math.max(...m));
}

/** 40 raw (un-normalized) features for a 19×19 binary grid. */
export function extractFeatures(grid, model) {
  return layer1(layer0(grid, model), model);
}

/** features / feat_max, computed in float32 like NumPy. */
export function normalizeFeatures(features, model) {
  return Float64Array.from(features, (v, j) => Math.fround(v / model.featMax[j]));
}

// ── Fully connected network (cnn.py section 7, dropout off) ─────────────────

export function softmax(z) {
  const max = Math.max(...z);
  const e = Float64Array.from(z, (v) => Math.exp(v - max));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

/** FCNetwork.forward(x, training=False): 40 → 128 (ReLU) → 10 (softmax). */
export function forward(x, model) {
  const { W1, b1, W2, b2, hidden, classes, nFeatures } = model;
  const a1 = new Float64Array(hidden);
  for (let h = 0; h < hidden; h++) {
    let z = 0;
    for (let i = 0; i < nFeatures; i++) z += W1[h * nFeatures + i] * x[i];
    a1[h] = Math.max(0, z + b1[h]);
  }
  const z2 = new Float64Array(classes);
  for (let k = 0; k < classes; k++) {
    let z = 0;
    for (let h = 0; h < hidden; h++) z += W2[k * hidden + h] * a1[h];
    z2[k] = z + b2[k];
  }
  return softmax(z2);
}

/** np.argmax: index of the first maximum. */
export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

/** draw_and_classify._jaccard: |a ∩ b| / |a ∪ b| over ink pixels, 0 if both empty. */
export function jaccard(a, b) {
  let inter = 0;
  let union = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] && b[i]) inter++;
    if (a[i] || b[i]) union++;
  }
  return union > 0 ? inter / union : 0;
}

/**
 * Python's format(x, '.1f'): correctly rounded, ties to even. toFixed agrees
 * except on exact binary ties (x*4 an odd integer, e.g. 6.25), where it
 * rounds up; a Jaccard of 1/16 shows "6.2%" in the desktop app, not "6.3%".
 */
export function formatFixed1(x) {
  const q = x * 4;
  if (Number.isInteger(q) && Math.abs(q) % 2 === 1) {
    let n = Math.floor(x * 10); // exact: x*10 = q*2.5
    if (n % 2 !== 0) n += 1;
    return (n / 10).toFixed(1);
  }
  return x.toFixed(1);
}

/**
 * Everything DrawApp.classify() computes and shows.
 * @param {ArrayLike<number>|string[]|number[][]} input 19×19 grid, 1 = ink
 */
export function classify(input, model) {
  const grid = toGrid(input, model.rows, model.cols);
  const features = extractFeatures(grid, model);
  const x = normalizeFeatures(features, model);
  const probabilities = forward(x, model);
  const index = argmax(probabilities);
  const confidence = probabilities[index] * 100;
  const similarity = jaccard(grid, model.baseGrids[index]) * 100;
  return {
    index,
    name: model.names[index],
    image: model.images[index],
    probabilities: Array.from(probabilities),
    confidence,
    similarity,
    confidenceText: `${formatFixed1(confidence)}%`,
    similarityText: `${formatFixed1(similarity)}%`,
    features: Array.from(features),
    normalized: Array.from(x),
  };
}
