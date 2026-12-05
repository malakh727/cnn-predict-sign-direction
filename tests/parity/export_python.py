"""
Parity test, step 1 of 2: run the Python model and record what it outputs.

For every image in test/ and testing_dataset/ (plus the 10 reference signs
and some synthetic grids: empty, full, seeded random) this records the
binary 19x19 grid, the predicted class, all 10 softmax probabilities, the
normalized feature vector, and the exact confidence / similarity strings the
desktop app shows. Results go to tests/parity/out/python.json.

The prediction runs through draw_and_classify.DrawApp.classify itself (with
stand-in labels instead of Tk widgets), so the strings are the ones the
desktop app displays. That needs the tkinter module to import, but no display.

Run from anywhere:  python3 tests/parity/export_python.py
Then:               node tests/parity/check_parity.mjs
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_FILE = os.path.join(ROOT, "tests", "parity", "out", "python.json")
LABELLED_SETS = ["test", "testing_dataset"]

os.chdir(ROOT)  # draw_and_classify loads parameter.npz and base_images/ by relative path
sys.path.insert(0, ROOT)

try:
    import draw_and_classify as app  # noqa: E402
except ImportError as exc:  # pragma: no cover
    sys.exit(f"Cannot import draw_and_classify ({exc}). Install python3-tk and retry.")
from cnn import extract_features, load_test_dataset  # noqa: E402


class _Label:
    """Stands in for a tk.Label: remembers the last text set by classify()."""

    def __init__(self):
        self.text = None

    def config(self, text):
        self.text = text


class _AppStub:
    def __init__(self, grid):
        self.grid = grid
        self.lbl_pred, self.lbl_conf, self.lbl_sim = _Label(), _Label(), _Label()
        self.ref_sign = None

    def _draw_ref(self, sign_id):
        self.ref_sign = sign_id


def run_python(grid):
    grid = np.asarray(grid, dtype=np.float32)
    stub = _AppStub(grid)
    app.DrawApp.classify(stub)              # the desktop app's own code path
    probs = np.array(app._nn.out, dtype=np.float64)  # softmax output of that call
    feats = extract_features(grid, app._kernels_l0, app._kernels_l1) / app._feat_max
    pred = int(np.argmax(probs))
    assert stub.ref_sign == pred
    return {
        "pred": pred,
        "probs": probs.tolist(),
        "features": feats.astype(np.float64).tolist(),
        "name_text": stub.lbl_pred.text,
        "conf_text": stub.lbl_conf.text,
        "sim_text": stub.lbl_sim.text,
    }


def rows(grid):
    return ["".join("1" if v else "0" for v in r) for r in grid]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    with open(os.path.join(ROOT, "web", "model.json")) as f:
        exported = json.load(f)["source_sha256"]
    if exported != sha256(os.path.join(ROOT, "parameter.npz")):
        sys.exit("web/model.json is stale: run python3 tools/export_model.py first.")

    samples = []
    for set_name in LABELLED_SETS:
        X, y, files = load_test_dataset(os.path.join(ROOT, set_name))
        for grid, label, fname in zip(X, y, files):
            samples.append({"set": set_name, "file": f"{set_name}/{fname}",
                            "label": int(label), "grid": grid})

    # Not used for accuracy: extra inputs to exercise the code like free drawing does.
    for i in range(10):
        samples.append({"set": "base_images", "file": f"base_images/{i}_0.png",
                        "label": i, "grid": app._load_base(i)})
    samples.append({"set": "synthetic", "file": "empty", "label": None,
                    "grid": np.zeros((19, 19), np.float32)})
    samples.append({"set": "synthetic", "file": "full", "label": None,
                    "grid": np.ones((19, 19), np.float32)})
    rng = np.random.RandomState(0)
    for k in range(40):
        density = 0.03 + 0.5 * k / 40
        samples.append({"set": "synthetic", "file": f"random-{k}", "label": None,
                        "grid": (rng.rand(19, 19) < density).astype(np.float32)})

    records = []
    for s in samples:
        out = run_python(s["grid"])
        records.append({"set": s["set"], "file": s["file"], "label": s["label"],
                        "grid": rows(s["grid"]), **out})

    print(f"Python model: {len(records)} grids classified")
    for set_name in LABELLED_SETS + ["base_images"]:
        rs = [r for r in records if r["set"] == set_name]
        ok = sum(r["pred"] == r["label"] for r in rs)
        print(f"  {set_name:16s} accuracy {ok}/{len(rs)} = {ok / len(rs) * 100:.1f}%")

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump({"model_sha256": exported, "records": records}, f)
    print(f"  wrote {os.path.relpath(OUT_FILE, ROOT)}")


if __name__ == "__main__":
    main()
