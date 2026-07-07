"""Optional: build the cold-start prior (head_pretrained.pt) from a public
facial-beauty dataset, so the model gives sensible scores before you've rated
much. Your own ratings then take over via normal retraining.

Recommended dataset: SCUT-FBP5500 (5500 faces, beauty scores 1-5).
  https://github.com/HCIILAB/SCUT-FBP5500-Database-Release
After downloading, you'll have an Images/ folder and a labels file.

Usage examples
--------------
# SCUT-FBP5500 style: a text/CSV file with "<filename> <score 1..5>" per line
python -m app.pretrain --images path/to/Images --labels path/to/All_labels.txt \
       --in-min 1 --in-max 5

# Generic CSV "filename,score" already on a 0..10 scale
python -m app.pretrain --images path/to/imgs --labels labels.csv

This script runs on YOUR machine (it needs the InsightFace model + the dataset).
It is never required — the app works from your own ratings without it.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config, faces, model as model_mod


def _read_labels(path: Path) -> dict[str, float]:
    labels: dict[str, float] = {}
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    # Try CSV first (filename,score); fall back to whitespace-separated.
    for line in text:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",") if "," in line else line.split()
        if len(parts) < 2:
            continue
        fname, raw = parts[0], parts[-1]
        try:
            labels[Path(fname).name] = float(raw)
        except ValueError:
            continue  # skip headers / malformed rows
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of face images")
    ap.add_argument("--labels", required=True, help="labels file (csv or txt)")
    ap.add_argument("--in-min", type=float, default=0.0, help="min of source scale")
    ap.add_argument("--in-max", type=float, default=10.0, help="max of source scale")
    ap.add_argument("--epochs", type=int, default=600)
    args = ap.parse_args()

    img_dir = Path(args.images)
    labels = _read_labels(Path(args.labels))
    print(f"Loaded {len(labels)} labels.")

    X, y = [], []
    span = max(1e-6, args.in_max - args.in_min)
    for i, (fname, raw) in enumerate(labels.items()):
        fpath = img_dir / fname
        if not fpath.exists():
            continue
        img = faces.decode_image(fpath.read_bytes())
        if img is None:
            continue
        face = faces.primary_face(img)
        if face is None:
            continue
        score10 = (raw - args.in_min) / span * config.SCORE_MAX
        X.append(face.embedding)
        y.append(float(np.clip(score10, 0, 10)))
        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1} / {len(labels)} ...")

    if len(y) < 50:
        print(f"Only {len(y)} usable faces — too few to make a useful prior.")
        return

    dev = model_mod.device()
    Xt = torch.tensor(np.stack(X), dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.float32, device=dev)

    m = model_mod.new_head().to(dev).train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    for ep in range(args.epochs):
        opt.zero_grad()
        loss = loss_fn(m(Xt), yt)
        loss.backward()
        opt.step()
        if (ep + 1) % 100 == 0:
            print(f"  epoch {ep + 1}: loss={loss.item():.4f}")

    model_mod.save_head(m, config.PRETRAINED_HEAD_PATH)
    print(f"Saved prior to {config.PRETRAINED_HEAD_PATH} ({len(y)} faces).")


if __name__ == "__main__":
    main()
