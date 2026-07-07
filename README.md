# Photo Rater

A personal, self-hosted tool that learns your taste and predicts a 0–10 score
for a face in a photo. It detects faces, skips males automatically, lets you
train it by rating photos with one tap, and retrains itself as you go.

It runs on your own machine. Built for Windows Server 2022 + RTX 5060.

---

## How it works (the short version)

Instead of training a huge image network from scratch (which would need far more
photos than you'll ever personally rate), it uses two pieces:

1. **InsightFace** finds the face, reads gender + age, and turns the face into a
   512-number "fingerprint" (an ArcFace embedding).
2. A **small model** learns to map that fingerprint to your 0–10 score. Because
   it's small, it retrains in seconds — so it can update constantly as you rate.

You optionally seed it with a public beauty dataset so it gives sensible scores
before you've rated much; your own ratings then take over.

---

## Setup (Windows, native — recommended)

Native is simpler than Docker for a single-user GPU app and gives the GPU
directly without WSL2 plumbing.

### 1. Install Python 3.12
From python.org. Tick **"Add Python to PATH"** during install.

### 2. Create a virtual environment (in this folder)
```bat
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install PyTorch for your RTX 5060 — this step is the one that bites people
The 5060 is a **Blackwell** GPU (sm_120). A plain `pip install torch` installs a
build with **no kernels for your GPU**, and you'll hit
`CUDA error: no kernel image is available`. Use the CUDA 12.8 build:

```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
If that build doesn't yet support sm_120 on your setup, use the nightly:
```bat
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

Verify the GPU is actually usable:
```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.zeros(1).cuda())"
```
You want `True` and no error on the `.cuda()` line.

### 4. Install the rest
```bat
pip install -r requirements.txt
```
(`onnxruntime-gpu` runs face detection on the GPU. If it gives you trouble,
`pip uninstall onnxruntime-gpu` then `pip install onnxruntime` — detection runs
on CPU, which is fine; it's plenty fast for this.)

### 5. Set a password and run
Edit `run.bat` and change `ADMIN_PASSWORD`, then double-click `run.bat`
(or run the `uvicorn` line yourself). First run downloads the InsightFace model
(~300 MB) automatically.

- Public page: **http://localhost:8000/**
- Admin page: **http://localhost:8000/admin**

---

## How to use it

**Admin page** (`/admin`):
- Enter your password (remembered in the browser).
- It shows you faces from the queue one at a time, with the face crop + full
  photo, and tap **0–10** to rate. Keys 0–9 work too; `-` or `=` = 10.
- **Males and no-face photos are auto-skipped** and never rated.
- Two review modes (buttons at the top): **Unrated queue** rates new photos
  (archived to `rated/`), and **Correct public uploads** shows only the photos
  people sent via the public page / Telegram, so you can fix the model's scores;
  corrected ones move to `corrected/`. Public uploads never mix into the unrated
  queue.
- **Upload training photos** adds files to the unrated queue. You can also just
  copy photos (or whole folders) straight into `data/unrated/` — subfolders are
  scanned recursively, and a photo's folder path is preserved when it's archived
  (`unrated/trip/a.jpg` -> `rated/trip/a.jpg`).
- **Reload settings** re-reads `settings.toml` without restarting (see below).
- **Retrain now** forces a retrain (it also auto-retrains every few ratings).

## Settings (`settings.toml`)

Edit `settings.toml` in the project root with any text editor, then click
**Reload settings** in admin (or restart). Anything you leave out falls back to
a sensible default. Available options:

- `skip_gender` — `"male"` (rate women only, default), `"female"` (rate men
  only), or `"none"` (rate everyone).
- `queue_order` — `"random"` (default) or `"alphabetical"`.
- `retrain_every_n_ratings` — auto-retrain cadence; `0` disables it.
- `min_detection_confidence` — 0.0–1.0; how sure the detector must be.
- `min_train_samples` — ratings needed before the model predicts.
- `face_crop_margin` — 0.0–1.0; padding around the face crop.
- `preview_max_side` — pixel size of the full-photo preview in admin.
- `admin_password` — leave empty to use the `ADMIN_PASSWORD` env var (the env
  var wins if both are set).

**Public page** (`/`):
- Anyone (or just you) uploads a photo and gets a score. Males get
  "not rated". Every upload is saved to `data/uploaded_by_public/` for later
  training/correction.

**Multiple faces in one photo:**
- **Admin**: every face is shown as a row of thumbnails. Click one (or use
  ←/→) to select it, then tap a score. In a group photo you can rate several
  faces — it advances to the next photo once you've rated all of them, or when
  you click **Next photo**. Males appear in the row marked "M" and can't be rated.
- **Public / Telegram**: the public page shows all faces; tap a thumbnail to see
  that face's score. The Telegram bot replies with a score for each face.

---

## Optional: seed it with a public dataset (cold-start prior)

Recommended: **SCUT-FBP5500** (5500 faces, beauty scores 1–5) —
https://github.com/HCIILAB/SCUT-FBP5500-Database-Release
After downloading you'll have an `Images/` folder and a labels file. Then:

```bat
python -m app.pretrain --images path\to\Images --labels path\to\All_labels.txt --in-min 1 --in-max 5
```
This writes `models/head_pretrained.pt`. The app uses it as a starting point;
your own ratings progressively override it. Entirely optional — the app works
without it.

---

## Folder map

```
data/unrated/            photos waiting to be rated (subfolders are scanned too)
data/uploaded_by_public/ everything uploaded on the public page (kept for training)
data/rated/              archive of photos you've rated from the unrated queue
data/corrected/          public uploads you've reviewed/corrected
data/skipped/            males / no-face / skipped photos
data/faces/              (reserved for cached crops)
data/ratings.sqlite3     your ratings + cached embeddings
models/head.pt           the model trained on YOUR taste
models/head_pretrained.pt optional public-dataset prior
```

---

## Reaching it from outside your network (your "proxy / Telegram" idea)

Two clean options, both keeping the app itself local:

- **Reverse proxy / tunnel**: put Caddy or Cloudflare Tunnel in front of
  `localhost:8000`. Use HTTPS and keep the admin password strong. The public
  page can stay open; admin is gated.
- **Telegram bot** (`app/telegram_bot.py`): send the bot a photo, it replies with
  the score using the same trained model. Run it as a **second process** next to
  the web server:
  ```bat
  set TELEGRAM_BOT_TOKEN=your_token_from_BotFather
  python -m app.telegram_bot
  ```
  Or edit + double-click `run_telegram.bat`. Notes:
  - The token is read from the environment and never stored in code. If a token
    leaks, run `/revoke` in BotFather and use the new one.
  - Restrict access with `set TELEGRAM_ALLOWED_CHAT_IDS=yourchatid` so only you
    can use it (find your ID via @userinfobot).
  - Photos sent to the bot are saved to `uploaded_by_public/` like web uploads,
    so you can pull and rate/correct them in admin.
  - The bot auto-reloads the model when you retrain — no restart needed.

---

## Requirement checklist

| # | Requirement | Where |
|---|---|---|
| 1 | Pretrained model rates 0–10 | `model.py`, prior via `pretrain.py` |
| 2 | Trained on your preferences | `trainer.py` + your ratings in DB |
| 3 | Two webpages | `static/public.html`, `static/admin.html` |
| 4 | Public upload + rate | `/api/rate` |
| 5 | Admin page | `/admin` |
| 6 | Review unrated folder, rate 0–10 | `/api/admin/next`, `/api/admin/rate` |
| 7 | Constant retraining | auto every N ratings + `/api/admin/retrain` |
| 8 | Admin uploads photos to train | `/api/admin/upload` |
| 9 | Find faces, show to admin | `faces.py`, face crop in admin |
| 10 | Detect male, don't rate | `faces.py` gender + auto-skip |
| 11 | A button per number | 0–10 button grid in admin |
| 12 | Save public uploads to a folder | `data/uploaded_by_public/` |
| 13 | Windows or Docker | native (recommended) + `Dockerfile` |
| 14 | RTX 5060 / 48 GB / 4c8t | trivial load; GPU used if available |
| 15 | Local-first | runs entirely on your machine |

---

## Troubleshooting

- **`no kernel image is available`** → wrong PyTorch build. Redo step 3 with the
  cu128 (or nightly cu128) index.
- **InsightFace won't install** → install the "Visual C++ Build Tools" (Desktop
  development with C++), then retry. Most Python 3.12 setups get a prebuilt wheel
  and don't need this.
- **Gender looks reversed** (rare, depends on the model build) → flip
  `MALE_SEX_LABEL` logic in `app/config.py`.
- **numpy errors from onnxruntime** → `pip install "numpy<2"`.
