"""The rating model.

Rather than training a big image network from scratch (which would need far
more photos than you'll personally rate), we train a SMALL head on top of the
512-d ArcFace embedding that InsightFace already produces. This is extremely
sample-efficient and retrains in seconds, which is what 'retrain constantly'
needs. The public-dataset prior (head_pretrained.pt) is used as the starting
point so the model is sensible before you've rated much (your cold-start choice).
"""
from __future__ import annotations
import threading

import numpy as np
import torch
import torch.nn as nn

from . import config

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_lock = threading.Lock()
_model: "RatingHead | None" = None


class RatingHead(nn.Module):
    def __init__(self, in_dim=config.EMBED_DIM, hidden=config.HIDDEN_DIMS,
                 dropout=config.DROPOUT):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # sigmoid -> bounded to the 0..10 score range
        return torch.sigmoid(self.net(x)).squeeze(-1) * config.SCORE_MAX


def device():
    return _device


def new_head() -> "RatingHead":
    return RatingHead().to(_device)


def save_head(model: "RatingHead", path):
    torch.save(model.state_dict(), path)


def _load_into(model: "RatingHead", path) -> bool:
    try:
        model.load_state_dict(torch.load(path, map_location=_device))
        return True
    except Exception:
        return False


def load_model() -> "RatingHead":
    """Load the live model. Prefer your trained head, then the pretrained prior,
    else a fresh head."""
    global _model
    with _lock:
        m = new_head()
        if config.HEAD_PATH.exists() and _load_into(m, config.HEAD_PATH):
            pass
        elif config.PRETRAINED_HEAD_PATH.exists():
            _load_into(m, config.PRETRAINED_HEAD_PATH)
        m.eval()
        _model = m
        return _model


def get_model() -> "RatingHead":
    return _model if _model is not None else load_model()


def set_model(model: "RatingHead"):
    global _model
    with _lock:
        model.eval()
        _model = model


@torch.no_grad()
def predict(embedding: np.ndarray) -> float | None:
    """Predict a 0..10 score for one face embedding.
    Returns None if there isn't enough signal yet (no trained head, no prior)."""
    from . import db
    have_prior = config.PRETRAINED_HEAD_PATH.exists() or config.HEAD_PATH.exists()
    if db.count_ratings() < config.MIN_TRAIN_SAMPLES and not have_prior:
        return None
    m = get_model()
    x = torch.from_numpy(np.asarray(embedding, np.float32)).unsqueeze(0).to(_device)
    return float(m(x).item())
