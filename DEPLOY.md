# Deploying the web demo to Cloudflare Pages

## What gets deployed

Only the `web/` folder, as a static site:

| File | Purpose |
| --- | --- |
| `index.html`, `style.css`, `app.js` | The page and its UI code |
| `model.js` | Inference: the JavaScript port of `cnn.py` |
| `model.json` | Weights, kernels and constants exported from `parameter.npz` |
| `examples.json` | The ten sample drawings from `testing_dataset/` |
| `signs/*.png` | Reference drawings (copies of `base_images/`) |
| `favicon.svg` | Tab icon |
| `_headers` | Response headers for Cloudflare Pages (security headers, a same-origin CSP). Pages reads this file and does not serve it |

The model runs in the visitor's browser. There is no server code, no API, no
database, no build step and no environment variable. About 200 KB in total
(about 77 KB compressed), well inside the free plan's limits (500 builds a month,
20,000 files per site, 25 MiB per file).

## One-time setup in the Cloudflare dashboard

Before you start: merge the `cloudflare-ready` branch into `master` and push
it to GitHub. The first deployment builds the production branch, and it fails
if `web/` isn't on that branch yet.

1. Log in to the [Cloudflare dashboard](https://dash.cloudflare.com/) and open
   **Workers & Pages** from the sidebar (it is under **Compute** in the newer
   navigation).
2. Click **Create** (or **Create application**).
3. **Important:** this screen now creates a **Worker** by default. Don't use
   its "Import a repository" or template options. Look for the link at the
   bottom: **"Looking to deploy Pages? Get started"** (some accounts show a
   **Pages** tab or a **Continue to Pages** link instead) and click it.
4. Choose **Import an existing Git repository** → **Get started**.
5. Choose **GitHub**, authorize the Cloudflare Pages app if asked, and give it
   access to `malakh727/cnn-predict-sign-direction` (the "Only select
   repositories" option is enough). Select the repository and click
   **Begin setup**.
6. Fill in **Set up builds and deployments** exactly like this:

   | Setting | Value |
   | --- | --- |
   | Project name | `cnn-sign-demo` (any free name; it becomes `https://<name>.pages.dev`) |
   | Production branch | `master` (this repository's default branch. If you rename it to `main`, use `main`) |
   | Framework preset | `None` |
   | Build command | *(leave empty)* |
   | Build output directory | `web` |
   | Root directory (advanced) | `/` (the default, the repository root) |
   | Environment variables | *(none)* |

7. Click **Save and Deploy**. The build log should show the `web` folder
   being uploaded (no install or build step). It finishes in under a minute.
8. Open the `https://<name>.pages.dev` URL it shows. If you get a DNS error
   straight away, wait a few minutes. Check that you can draw, that
   **Classify** gives a result, and that the sample buttons work.
9. In `README.md`, replace the line
   `**Live demo:** coming soon — see [DEPLOY.md](DEPLOY.md)` with the real URL,
   then commit and push.

Optional:

- **Fewer builds:** in the project, under **Settings** → **Build** → **Build
  watch paths**, include only `web/*`. Then commits that only touch the Python
  code or the datasets don't trigger a deployment.
- **Custom domain:** **Custom domains** → **Set up a custom domain**.
- **Preview deployments:** every other branch you push gets its own preview URL
  (`https://<branch>.<name>.pages.dev`), which is handy for checking changes
  before merging.

## Updating the demo after retraining

The page reads everything from `web/model.json`, so a retrained model needs a
re-export:

```bash
# 1. Retrain: set TEST_MODE = False in cnn.py, then
python3 cnn.py                      # overwrites parameter.npz
#    (set TEST_MODE back to True afterwards)

# 2. Export for the browser
python3 tools/export_model.py       # rewrites web/model.json (and examples/signs if needed)

# 3. Check that the browser code still matches Python exactly
tests/parity/run.sh                 # must end with PASS; also prints the new accuracies

# 4. Commit and push to the production branch
git add parameter.npz web/
git commit -m "Retrain model and re-export web demo"
git push
```

Cloudflare Pages redeploys automatically on every push to the production
branch. `python3 tools/export_model.py --check` exits with an error if
`web/model.json` doesn't match the current `parameter.npz`, which is useful as
a pre-commit or CI check.

If the accuracy changes, also update the figures written in `web/index.html`
(the "How it works" facts) and in `README.md`. They are plain text, not
computed.

If you change the model's structure (kernels, layer sizes, pooling), port the
change to `web/model.js` too. The parity test fails until the two agree.

## Status / needs more work

- **Not deployed yet.** The Cloudflare project still has to be created (steps
  above), and the README's live-demo line updated afterwards.
- **Branch name.** The repository's default branch is `master`, not `main`.
  The Pages production branch must match whichever one you merge into.
- **Overconfident on free drawings.** The model, like the Python app, always
  picks one of the ten signs. It has no "unknown" class and no rejection
  threshold, and it often reports close to 100% confidence for scribbles (an
  empty grid shows "All directions" at 100.0%). The demo reproduces this
  faithfully. Fixing it would mean changing and retraining the model.
- **Hand-written figures.** Accuracy numbers on the page and in the README are
  typed in, not generated.
- **No CI.** The parity test and `export_model.py --check` run locally. A small
  GitHub Actions workflow could run both on every push.
- **Outdated notes.** `HOW_TO_RUN.md` and parts of `explain.md` still say
  training writes `model_weights.npz` and `feat_max.npy`. The current
  `cnn.py` reads and writes `parameter.npz`.
- **Fonts.** The page uses system fonts only (no downloads). Headings use a
  DIN-style face where one is installed (Bahnschrift on Windows, DIN Alternate
  on macOS/iOS) and a regular sans-serif elsewhere.
