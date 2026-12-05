# Traffic sign CNN from scratch

A convolutional neural network written from scratch in NumPy and Pillow (no ML
framework) that recognises 10 traffic signs drawn on a 19 × 19 black-and-white
grid. It comes with a desktop drawing app (tkinter) and a static web demo that
runs the same model in the browser.

**Live demo:** coming soon — see [DEPLOY.md](DEPLOY.md)

Built by Malak Hasan Mansour for a university AI and machine learning course
(see [report.md](report.md)).

## Results

| | |
| --- | --- |
| Accuracy on the course test set | **93.0%** (from [report.md](report.md)) |
| Accuracy on `testing_dataset/` (200 held-out images) | 93.5% (187/200) |
| Training data | 1,520 augmented images, 152 per sign, made from one drawing per sign |
| Model | 10 fixed 5 × 5 kernels → 40 features → fully connected 40 → 128 → 10 |
| Trained parameters | 6,538 (only the fully connected layers are trained) |

The `testing_dataset/` figure was measured with the current `parameter.npz` by
the parity test below, which gets the same number from Python and from the
browser code. `test/` scores 99.7% (299/300), but those images are a split of
`dataset/`, and `cnn.py` trains on all of `dataset/`, so they are not held out.

The ten signs (class number → name, as in `SIGN_NAMES` in `cnn.py`):
0 All directions, 1 Closed Road, 2 To the Right, 3 To the Left,
4 Keep Straight, 5 Turn Right, 6 Turn Left, 7 U-Turn, 8 Pass to the right,
9 Pass to the left. The reference drawings are in `base_images/`.

## How it works

1. **Binarize.** The image is converted to grayscale at 19 × 19; pixels darker
   than 128 become 1 (ink), the rest 0.
2. **Layer 0: fixed kernels.** Ten hand-designed 5 × 5 kernels (horizontal,
   vertical and diagonal lines, top/bottom/left/right edges, two L-shaped bends)
   are convolved with stride 2 (19 × 19 → 8 × 8), passed through ReLU and
   2 × 2 max-pooled (→ 4 × 4). Result: 4 × 4 × 10.
3. **Layer 1: position features.** For each of the 10 maps, four 2 × 2 kernels
   with stride 2 are applied, followed by ReLU and a max, giving 10 × 4 = 40
   features. (`explain.md` calls these quadrant detectors. With stride 2 on a
   4 × 4 map, each kernel picks the same cell (top-left, top-right, bottom-left
   or bottom-right) of every 2 × 2 block, so a feature is the largest value
   at that position across the four blocks.)
4. **Normalize.** Each feature is divided by its maximum over the training set
   (`feat_max`, stored in `parameter.npz`).
5. **Fully connected network.** 40 → 128 (ReLU) → 10 (softmax), trained with
   cross-entropy and per-sample gradient descent (learning rate 0.005), dropout 0.2 on
   the hidden layer, for 700 epochs. Only this part has trainable weights.
6. **Answer.** The class with the highest probability is the prediction, and
   that probability is the *confidence*. The apps also show *similarity*: the
   Jaccard index between the drawing and the reference drawing of the predicted
   sign (shared ink ÷ total ink).

`explain.md` walks through the code in detail.

## Web demo

`web/` is a static site with no build step and no dependencies. The browser
loads `model.json` and classifies drawings locally in JavaScript. Nothing is
sent to a server.

- Draw with the mouse (left-drag draws, right-drag erases), with touch (use the
  Draw/Erase toggle), or with the keyboard (arrow keys move, Space paints).
- **Classify** shows the predicted sign, confidence, similarity, the reference
  drawing and all ten probabilities. **Clear** resets the grid.
- Ten sample buttons load one drawing per sign from `testing_dataset/`.

`web/model.js` is a line-by-line port of the inference in `cnn.py` and
`draw_and_classify.py`. It is a plain ES module, so it also runs in Node.

Run it locally (any static server works):

```bash
python3 -m http.server 8000 --directory web
# or, to match Cloudflare Pages (headers file included):
npx wrangler pages dev web
```

### Exporting the model

`web/model.json` is generated. Don't edit it by hand:

```bash
python3 tools/export_model.py          # writes web/model.json, web/examples.json, web/signs/
python3 tools/export_model.py --check  # exits 1 if those files are out of date
```

The script reads `parameter.npz` and the kernels, constants and sign names from
`cnn.py`. Its output is deterministic.

### Parity test

The parity test checks that the browser code gives the same answers as the Python app:

```bash
tests/parity/run.sh
```

`export_python.py` runs `DrawApp.classify` from `draw_and_classify.py` on all
500 images in `test/` and `testing_dataset/`, the 10 reference signs and 42
synthetic grids, and records the predicted class, the probabilities, the
features and the strings the app displays. `check_parity.mjs` runs
`web/model.js` on the same grids. The test fails on any different class or
displayed string, or any probability more than 1e-6 apart. Current result: all 552
grids match, and the largest probability difference is about 2e-15.

Requirements: Python 3 with numpy, Pillow and the tkinter module (no display
needed), and Node 20.19+ or 22.12+.

## Running the Python code

Requirements: Python 3, `pip install numpy pillow`, and tkinter for the drawing
app (`sudo apt-get install python3-tk` on Debian/Ubuntu). Tested with numpy 1.26
and Pillow 9. Run everything from the repository root: the scripts use relative
paths.

**Drawing app.** Draw a sign and click Classify:

```bash
python3 draw_and_classify.py
```

**Evaluate a test folder.** `cnn.py` ships with `TEST_MODE = True`: it loads
`parameter.npz` and evaluates every `<class>_<n>.png` in `TEST_DIR`. `TEST_DIR`
defaults to `../TestingImages` (the course's test set, not in this repo). Set it to
`"testing_dataset"` to use the bundled set.

```bash
python3 cnn.py
```

**Train.** Set `TEST_MODE = False` in `cnn.py` and run `python3 cnn.py`. It
trains on `dataset/` for 700 epochs and overwrites
`parameter.npz`. Then run `python3 tools/export_model.py` and the parity test
to update the web demo.

**Regenerate data.** `generate_dataset.py` builds `dataset/` (152 augmented
images per sign) from `base_images/`, `split_dataset.py` splits it into
`train/` and `test/`, and `generate_testing_dataset.py` builds
`testing_dataset/` with different augmentations.

## Project layout

| Path | What it is |
| --- | --- |
| `cnn.py` | Current model: feature extraction, FC network, training and test mode |
| `draw_and_classify.py` | tkinter drawing app |
| `parameter.npz` | Trained weights (`W1`, `b1`, `W2`, `b2`) and `feat_max`, loaded by both apps |
| `base_images/` | One reference drawing per sign (`<class>_0.png`) |
| `dataset/` | 1,520 augmented training images |
| `train/`, `test/` | 80/20 split of `dataset/` |
| `testing_dataset/` | 200 images with different augmentations, not used for training |
| `generate_dataset.py`, `split_dataset.py`, `generate_testing_dataset.py` | Data generation |
| `web/` | Static web demo (deployed to Cloudflare Pages) |
| `tools/export_model.py` | Writes `web/model.json` and friends from `parameter.npz` |
| `tests/parity/` | Python and JavaScript parity test |
| `report.md`, `explain.md`, `HOW_TO_RUN.md`, `plan-feature.md` | Course report, code walkthrough, notes |

**Earlier iterations**, kept for reference and not used by the current code:

| Path | What it is |
| --- | --- |
| `cnn_v1.py` | First version: 4 kernels (lines and diagonals), 10 features |
| `cnn_v2.py` | 8 kernels, 16 features, 128 hidden units |
| `cnn_v3.py` | 8 kernels, 32 position features |
| `cnn_v4.py` | Adds dropout (0.3), trained on 1,500 images |
| `generate_dataset_v1.py` | First data generator (800 images) |
| `generate_mock_test.py`, `eval_mock.py` | Mock test-set generator and evaluator for the earlier 32-feature model |
| `model_weights.npz`, `feat_max.npy` | The current weights in the older two-file format; the current code reads `parameter.npz` instead |

## Deployment

The web demo is deployed as a static site on Cloudflare Pages (free plan): no
build command, output directory `web`. Pushing to the production branch
redeploys it. [DEPLOY.md](DEPLOY.md) has the step-by-step dashboard setup and
the update workflow after retraining.
