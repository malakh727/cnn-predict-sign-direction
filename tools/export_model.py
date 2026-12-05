"""
Export the trained model for the in-browser demo.

Writes, from the files the Python app actually uses (cnn.py + parameter.npz):

  web/model.json      kernels, feat_max, FC weights/biases, constants,
                      sign names and the binarized reference grids
  web/examples.json   one sample grid per sign from testing_dataset/
  web/signs/*.png     byte-for-byte copies of base_images/<id>_0.png
                      with readable names (e.g. 2-to-the-right.png)

The output is deterministic: running it twice gives identical files.

Usage (from anywhere):
    python3 tools/export_model.py           # write the files
    python3 tools/export_model.py --check   # exit 1 if the files are stale

Run it again after retraining (python3 cnn.py with TEST_MODE = False),
then commit the changed files under web/.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cnn  # noqa: E402  (needs ROOT on sys.path)

PARAMS_FILE = os.path.join(ROOT, "parameter.npz")
BASE_DIR = os.path.join(ROOT, "base_images")
EXAMPLES_DIR = os.path.join(ROOT, "testing_dataset")
WEB_DIR = os.path.join(ROOT, "web")
SIGNS_DIR = os.path.join(WEB_DIR, "signs")


# ── helpers ──────────────────────────────────────────────────────────────────

def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def sign_image_name(sign_id):
    return f"{sign_id}-{slug(cnn.SIGN_NAMES[sign_id])}.png"


def grid_rows(arr):
    """19x19 binary array -> list of 19 strings of '0'/'1' (row-major)."""
    return ["".join("1" if v else "0" for v in row) for row in arr]


def to_list(a):
    """numpy array -> nested Python lists of exact Python numbers.

    float32/float64 values become Python floats holding the exact same value;
    json then writes the shortest decimal that round-trips to that double, so
    JavaScript's JSON.parse recovers the identical number.
    """
    a = np.asarray(a)
    if a.dtype.kind == "f":
        return a.astype(np.float64).tolist()
    return a.tolist()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def encode(value, indent=0):
    """JSON with one matrix row per line: readable diffs, still compact."""
    pad = " " * indent
    compact = json.dumps(value, separators=(",", ":"))
    if len(compact) <= 100:
        return pad + compact
    if isinstance(value, dict):
        items = [f'{pad}  {json.dumps(k)}: {encode(v, indent + 2).lstrip()}'
                 for k, v in value.items()]
        return pad + "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and value and isinstance(value[0], (list, dict, str)):
        rows = [encode(v, indent + 2) for v in value]
        return pad + "[\n" + ",\n".join(rows) + "\n" + pad + "]"
    return pad + compact


# ── build ────────────────────────────────────────────────────────────────────

def build_model():
    data = np.load(PARAMS_FILE)
    kernels_l0 = cnn.get_fixed_kernels()
    kernels_l1 = cnn.get_layer1_kernels(len(kernels_l0))
    n_features = kernels_l1.shape[1]

    W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]
    feat_max = data["feat_max"]
    assert W1.shape == (cnn.HIDDEN_SIZE, n_features), W1.shape
    assert W2.shape == (cnn.NUM_CLASSES, cnn.HIDDEN_SIZE), W2.shape
    assert feat_max.shape == (n_features,), feat_max.shape
    # The browser emulates these exact dtypes (see web/model.js).
    assert feat_max.dtype == np.float32, feat_max.dtype

    names = [cnn.SIGN_NAMES[i] for i in range(cnn.NUM_CLASSES)]
    base_grids = [grid_rows(cnn.load_and_binarize(os.path.join(BASE_DIR, f"{i}_0.png")))
                  for i in range(cnn.NUM_CLASSES)]

    return {
        "format": 1,
        "generated_by": "tools/export_model.py",
        "source": "parameter.npz",
        "source_sha256": sha256(PARAMS_FILE),
        "img_size": list(cnn.IMG_SIZE),
        "binarize_threshold": cnn.THRESHOLD,
        "num_classes": cnn.NUM_CLASSES,
        "sign_names": names,
        "sign_images": [f"signs/{sign_image_name(i)}" for i in range(cnn.NUM_CLASSES)],
        "layer0": {"conv_stride": 2, "pool_size": 2, "pool_stride": 2},
        "layer1": {"conv_stride": 2},
        "kernels_l0": to_list(kernels_l0.astype(np.int64)),
        "kernels_l1": to_list(kernels_l1.astype(np.int64)),
        "feat_max": to_list(feat_max),
        "fc": {
            "W1": to_list(W1),
            "b1": to_list(b1),
            "W2": to_list(W2),
            "b2": to_list(b2),
        },
        "base_grids": base_grids,
    }


def build_examples():
    """Lowest-numbered image of each sign in testing_dataset/ (held out from training)."""
    by_sign = {}
    for fname in os.listdir(EXAMPLES_DIR):
        m = re.fullmatch(r"(\d+)_(\d+)\.png", fname)
        if not m:
            continue
        sign, version = int(m.group(1)), int(m.group(2))
        if sign not in by_sign or version < by_sign[sign][0]:
            by_sign[sign] = (version, fname)
    examples = []
    for sign in sorted(by_sign):
        fname = by_sign[sign][1]
        arr = cnn.load_and_binarize(os.path.join(EXAMPLES_DIR, fname))
        examples.append({
            "file": f"testing_dataset/{fname}",
            "label": sign,
            "grid": grid_rows(arr),
        })
    return {"generated_by": "tools/export_model.py", "examples": examples}


def outputs():
    """Map of output path -> bytes."""
    files = {
        os.path.join(WEB_DIR, "model.json"): (encode(build_model()) + "\n").encode(),
        os.path.join(WEB_DIR, "examples.json"): (encode(build_examples()) + "\n").encode(),
    }
    for i in range(cnn.NUM_CLASSES):
        with open(os.path.join(BASE_DIR, f"{i}_0.png"), "rb") as f:
            files[os.path.join(SIGNS_DIR, sign_image_name(i))] = f.read()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 if any output is missing or stale")
    args = parser.parse_args()

    stale = []
    for path, content in outputs().items():
        rel = os.path.relpath(path, ROOT)
        current = open(path, "rb").read() if os.path.exists(path) else None
        if current == content:
            print(f"  up to date  {rel}")
            continue
        stale.append(rel)
        if args.check:
            print(f"  STALE       {rel}")
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(content)
            print(f"  wrote       {rel}  ({len(content):,} bytes)")

    if args.check and stale:
        print("\nRun: python3 tools/export_model.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
