"""Training. Fast enough to run synchronously, but we also expose an async
trigger so HTTP requests never block on it."""
from __future__ import annotations
import threading

import numpy as np
import torch
import torch.nn as nn

from . import config, db, model as model_mod

_train_lock = threading.Lock()
_status = {"training": False, "last_loss": None, "last_n": 0}


def status() -> dict:
    return dict(_status)


def _init_head() -> model_mod.RatingHead:
    """Start training from the pretrained prior if we have one, else fresh."""
    m = model_mod.new_head()
    if config.PRETRAINED_HEAD_PATH.exists():
        try:
            m.load_state_dict(torch.load(config.PRETRAINED_HEAD_PATH,
                                         map_location=model_mod.device()))
        except Exception:
            pass
    return m


def train_now() -> dict:
    """Train the head on all of your ratings. Returns a small status dict."""
    if not _train_lock.acquire(blocking=False):
        return {"ok": False, "reason": "already_training"}
    try:
        _status["training"] = True
        X, y = db.get_training_data()
        n = len(y)
        if n < config.MIN_TRAIN_SAMPLES:
            _status.update(last_n=n, last_loss=None)
            return {"ok": False, "reason": "not_enough_data", "n": n}

        dev = model_mod.device()
        Xt = torch.from_numpy(X).to(dev)
        yt = torch.from_numpy(y).to(dev)

        m = _init_head().to(dev).train()
        opt = torch.optim.Adam(m.parameters(), lr=config.LEARNING_RATE,
                               weight_decay=config.WEIGHT_DECAY)
        loss_fn = nn.SmoothL1Loss()
        last = None
        for _ in range(config.TRAIN_EPOCHS):
            opt.zero_grad()
            pred = m(Xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()
            last = float(loss.item())

        model_mod.save_head(m, config.HEAD_PATH)
        model_mod.set_model(m)
        _status.update(last_loss=last, last_n=n)
        return {"ok": True, "n": n, "loss": last}
    finally:
        _status["training"] = False
        _train_lock.release()


def train_async():
    threading.Thread(target=train_now, daemon=True).start()


def maybe_retrain(total_after_add: int):
    """Auto-retrain on the configured cadence (req #7). 0 = never."""
    n = config.RETRAIN_EVERY_N_RATINGS
    if n and total_after_add % n == 0:
        train_async()
