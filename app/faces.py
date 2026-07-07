"""Face analysis: detect faces, read gender/age, produce ArcFace embeddings,
and make a displayable crop. Wraps InsightFace's buffalo_l model pack, which
gives detection + alignment + gender/age + embedding in one shot.

This covers three requirements at once:
  - find faces and show them to the admin (#9)
  - detect males and skip them (#10)
  - produce the 512-d embedding the rating model trains on
"""
from __future__ import annotations
import base64
from dataclasses import dataclass

import cv2
import numpy as np

from . import config

_app = None  # lazily-initialised InsightFace FaceAnalysis singleton


def _get_app():
    """Load the model once. Tries GPU first, falls back to CPU."""
    global _app
    if _app is not None:
        return _app
    from insightface.app import FaceAnalysis
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    # ctx_id=0 -> GPU 0; InsightFace falls back to CPU if CUDA provider is absent.
    app.prepare(ctx_id=0, det_size=(640, 640))
    _app = app
    return _app


@dataclass
class DetectedFace:
    bbox: tuple              # (x1, y1, x2, y2)
    det_score: float
    sex: str                 # 'M' or 'F'
    age: int
    is_male: bool
    embedding: np.ndarray    # L2-normalised 512-d float32
    crop_b64: str            # PNG data-URI of the cropped face (for display)


def decode_image(data: bytes) -> np.ndarray | None:
    """Bytes -> BGR numpy image (the format InsightFace expects)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _crop_to_data_uri(img: np.ndarray, bbox) -> str:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    m = config.FACE_CROP_MARGIN
    x1 = max(0, int(x1 - bw * m)); y1 = max(0, int(y1 - bh * m))
    x2 = min(w, int(x2 + bw * m)); y2 = min(h, int(y2 + bh * m))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _to_detected(img: np.ndarray, face) -> DetectedFace:
    bbox = tuple(int(v) for v in face.bbox)
    # face.sex is 'M'/'F'; fall back to face.gender (1 == male) if absent.
    sex = getattr(face, "sex", None)
    if sex is None:
        sex = "M" if int(getattr(face, "gender", 0)) == 1 else "F"
    is_male = (sex == config.MALE_SEX_LABEL)
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = face.embedding / (np.linalg.norm(face.embedding) + 1e-9)
    return DetectedFace(
        bbox=bbox,
        det_score=float(face.det_score),
        sex=sex,
        age=int(getattr(face, "age", -1)),
        is_male=is_male,
        embedding=np.asarray(emb, dtype=np.float32),
        crop_b64=_crop_to_data_uri(img, bbox),
    )


def analyze_image(img: np.ndarray) -> list[DetectedFace]:
    """Return all confident faces, largest first."""
    faces = _get_app().get(img)
    out = [
        _to_detected(img, f)
        for f in faces
        if float(f.det_score) >= config.MIN_DET_SCORE
    ]
    out.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
             reverse=True)
    return out


def primary_face(img: np.ndarray) -> DetectedFace | None:
    """The single most relevant face (largest, most confident)."""
    faces = analyze_image(img)
    return faces[0] if faces else None
