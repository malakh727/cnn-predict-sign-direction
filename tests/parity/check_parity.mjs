// Parity test, step 2 of 2: run web/model.js on the grids recorded by
// export_python.py and require the same answers as the Python app.
//
//   node tests/parity/check_parity.mjs
//
// Checks per grid: same predicted class, every probability within 1e-6,
// bit-identical normalized features, identical sign name, confidence and
// similarity strings. Exits 1 on any mismatch.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseModel, classify } from '../../web/model.js';

const TOLERANCE = 1e-6;
const root = fileURLToPath(new URL('../../', import.meta.url));
const read = (p) => JSON.parse(readFileSync(root + p, 'utf8'));

const modelJson = read('web/model.json');
const model = parseModel(modelJson);
let python;
try {
  python = read('tests/parity/out/python.json');
} catch {
  console.error('Missing tests/parity/out/python.json: run python3 tests/parity/export_python.py first.');
  process.exit(1);
}
if (python.model_sha256 !== modelJson.source_sha256) {
  console.error('python.json was made with a different model: rerun export_python.py.');
  process.exit(1);
}

const failures = [];
let maxDiff = 0;
const stats = new Map(); // set -> { n, ok }

for (const r of python.records) {
  const js = classify(r.grid, model);
  const problems = [];
  if (js.index !== r.pred) problems.push(`class ${js.index} vs ${r.pred}`);
  r.probs.forEach((p, i) => {
    const d = Math.abs(js.probabilities[i] - p);
    maxDiff = Math.max(maxDiff, d);
    if (!(d <= TOLERANCE)) problems.push(`p[${i}] differs by ${d}`);
  });
  if (r.features.some((v, i) => v !== js.normalized[i])) problems.push('features differ');
  if (js.name !== r.name_text) problems.push(`name "${js.name}" vs "${r.name_text}"`);
  if (js.confidenceText !== r.conf_text) problems.push(`confidence ${js.confidenceText} vs ${r.conf_text}`);
  if (js.similarityText !== r.sim_text) problems.push(`similarity ${js.similarityText} vs ${r.sim_text}`);
  if (problems.length) failures.push(`${r.file}: ${problems.join('; ')}`);

  if (r.label !== null) {
    const s = stats.get(r.set) ?? { n: 0, ok: 0 };
    s.n += 1;
    s.ok += js.index === r.label ? 1 : 0;
    stats.set(r.set, s);
  }
}

console.log(`JavaScript model: ${python.records.length} grids classified`);
for (const [set, { n, ok }] of stats) {
  console.log(`  ${set.padEnd(16)} accuracy ${ok}/${n} = ${((ok / n) * 100).toFixed(1)}%`);
}
console.log(`  max |p_js - p_py| = ${maxDiff.toExponential(2)} (tolerance ${TOLERANCE})`);

if (failures.length) {
  console.error(`\nFAIL: ${failures.length} grid(s) differ`);
  for (const f of failures.slice(0, 20)) console.error(`  ${f}`);
  process.exit(1);
}
console.log('\nPASS: classes, probabilities, features and displayed strings match the Python app.');
