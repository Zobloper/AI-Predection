"""FastAPI backend wiring everything together.

Public page  (/)      : upload a photo -> get a 0..10 score (males skipped).
Admin page   (/admin) : review the unrated queue, rate with 0..10 buttons,
                        upload training photos, pull public uploads, retrain.
"""
from __future__ import annotations
import base64
import os
import random
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, db, faces, model as model_mod, trainer

app = FastAPI(title="Photo Rater")
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

# filename -> (embedding, sex, age), filled when /next shows a photo so that
# rating reuses the SAME detection instead of running it again.
_review_cache: dict = {}


@app.on_event("startup")
def _startup():
    db.init_db()
    model_mod.load_model()  # warms the rating head (InsightFace loads on first use)


# ---- helpers -----------------------------------------------------------
def require_admin(token: str | None):
    if token != config.ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid admin password")


def _unique_name(original: str) -> str:
    ext = Path(original).suffix.lower()
    if ext not in config.ALLOWED_EXT:
        ext = ".jpg"
    return f"{int(time.time())}_{uuid.uuid4().hex[:8]}{ext}"


def _encode_preview(img: np.ndarray, max_side: int | None = None) -> str:
    if max_side is None:
        max_side = config.PREVIEW_MAX_SIDE
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _list_images(folder: Path) -> list[Path]:
    """All images in this folder AND its subfolders (recursive)."""
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in config.ALLOWED_EXT)


def _sanitize_filenames(folder: Path) -> int:
    """Rename awkwardly-named image files so they can be used normally —
    e.g. Android trash files like '.trashed_2324234.jpg' become
    'trashed_2324234.jpg'. Strips leading dots/spaces. Collision-safe.
    Returns how many files were renamed."""
    renamed = 0
    for root, _dirs, files in os.walk(folder):
        for fn in files:
            if Path(fn).suffix.lower() not in config.ALLOWED_EXT:
                continue
            clean = fn.lstrip(". ").strip()
            if not clean or clean == fn:
                continue
            target = Path(root) / clean
            if target.exists():
                stem, suffix = Path(clean).stem, Path(clean).suffix
                i = 1
                while target.exists():
                    target = Path(root) / f"{stem}__{i}{suffix}"
                    i += 1
            try:
                (Path(root) / fn).rename(target)
                renamed += 1
            except OSError:
                pass
    return renamed


def _safe_relpath(base: Path, relpath: str) -> Path | None:
    """Resolve a client-supplied relative path under `base`, or None if it tries
    to escape (path traversal). Forward or back slashes are accepted."""
    rel = (relpath or "").strip().replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        return None
    p = base / rel
    try:
        p.resolve().relative_to(base.resolve())
    except (ValueError, RuntimeError):
        return None
    return p


def _move_preserving(src: Path, src_base: Path, dest_base: Path) -> Path:
    """Move src into dest_base, keeping its subfolder path relative to src_base
    (unrated/trip/a.jpg -> rated/trip/a.jpg). Renames on name clash."""
    rel = src.resolve().relative_to(src_base.resolve())
    target = dest_base / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        stem, suffix = target.stem, target.suffix
        i = 1
        while target.exists():
            target = target.parent / f"{stem}__{i}{suffix}"
            i += 1
    src.rename(target)
    return target


def _source_dirs(source: str):
    """Map a review source to (folder to read from, folder to archive into)."""
    if source == "public":
        return config.PUBLIC_UPLOAD_DIR, config.CORRECTED_DIR
    return config.UNRATED_DIR, config.RATED_DIR


def _ckey(source: str, name: str) -> str:
    return f"{source}:{name}"


# ---- pages -------------------------------------------------------------
@app.get("/")
def public_page():
    return FileResponse(config.STATIC_DIR / "public.html")


@app.get("/admin")
def admin_page():
    return FileResponse(config.STATIC_DIR / "admin.html")


@app.get("/api/health")
def health():
    import torch
    return {"ok": True, "gpu": torch.cuda.is_available(),
            "ratings": db.count_ratings()}


# ---- public: rate a photo (req #4, #10, #11 display, #12 save) ---------
@app.post("/api/rate")
async def rate(file: UploadFile = File(...)):
    data = await file.read()
    img = faces.decode_image(data)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image")

    # Always keep the public upload for later training / correction (#12).
    saved = config.PUBLIC_UPLOAD_DIR / _unique_name(file.filename or "upload.jpg")
    saved.write_bytes(data)

    found = faces.analyze_image(img)  # all faces, largest first
    if not found:
        return {"status": "no_face", "message": "No face detected in this photo."}

    out = []
    for i, f in enumerate(found):
        item = {"index": i, "face": f.crop_b64, "sex": f.sex, "age": f.age,
                "is_male": f.is_male, "score": None, "note": ""}
        if config.skip_face(f.sex):
            item["note"] = f"{'male' if f.sex == 'M' else 'female'} — not rated"
        else:
            s = model_mod.predict(f.embedding)
            if s is None:
                item["note"] = "model not trained yet"
            else:
                item["score"] = round(s, 1)
        out.append(item)
    return {"status": "ok", "faces": out}


# ---- admin: stats ------------------------------------------------------
@app.get("/api/admin/stats")
def admin_stats(x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    return {
        "ratings": db.count_ratings(),
        "unrated": len(_list_images(config.UNRATED_DIR)),
        "public_pending": len(_list_images(config.PUBLIC_UPLOAD_DIR)),
        "has_trained_model": config.HEAD_PATH.exists(),
        "has_prior": config.PRETRAINED_HEAD_PATH.exists(),
        "training": trainer.status(),
        "recent": db.recent_ratings(10),
        "settings": dict(config.SETTINGS),
    }


# ---- admin: reload settings.toml without restarting --------------------
@app.post("/api/admin/reload_settings")
def admin_reload_settings(x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    config.load_settings()
    return {"status": "ok", "settings": dict(config.SETTINGS)}


# ---- admin: get next photo to review (req #6, #9; auto-skips males #10) -
@app.get("/api/admin/next")
def admin_next(source: str = "unrated", x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    src_dir, _ = _source_dirs(source)
    _sanitize_filenames(src_dir)  # fix '.trashed_*.jpg' and similar
    files = _list_images(src_dir)
    if config.QUEUE_ORDER == "random":
        random.shuffle(files)
    # otherwise _list_images already returns them sorted (alphabetical)
    for path in files[:200]:  # bounded scan; we move files so it makes progress
        img = faces.decode_image(path.read_bytes())
        if img is None:
            _move_preserving(path, src_dir, config.SKIPPED_DIR)
            continue
        found = faces.analyze_image(img)
        if not found:
            _move_preserving(path, src_dir, config.SKIPPED_DIR)  # no face
            continue
        rateable = [f for f in found if not config.skip_face(f.sex)]
        if not rateable:
            _move_preserving(path, src_dir, config.SKIPPED_DIR)  # all skipped sex
            continue

        rel = path.relative_to(src_dir).as_posix()  # keeps subfolder structure
        # cache every face so rating reuses this detection (no second pass)
        _review_cache[_ckey(source, rel)] = [
            {"embedding": f.embedding, "sex": f.sex, "age": f.age, "is_male": f.is_male}
            for f in found
        ]
        faces_payload = [
            {"index": i, "face": f.crop_b64, "sex": f.sex, "age": f.age,
             "is_male": f.is_male, "rateable": not config.skip_face(f.sex)}
            for i, f in enumerate(found)
        ]
        return {
            "status": "ok",
            "source": source,
            "filename": rel,
            "preview": _encode_preview(img),
            "faces": faces_payload,
            "rateable_count": len(rateable),
            "remaining": len(files),
        }
    return {"status": "empty", "source": source, "message": "Nothing left here."}


# ---- admin: submit a rating (req #6, #11) ------------------------------
@app.post("/api/admin/rate")
def admin_rate(filename: str = Form(...), score: float = Form(...),
               face_index: int = Form(0), source: str = Form("unrated"),
               x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    src_dir, _ = _source_dirs(source)
    path = _safe_relpath(src_dir, filename)
    key = _ckey(source, filename)
    if path is None or not path.exists():
        _review_cache.pop(key, None)
        return {"status": "gone"}

    score = max(config.SCORE_MIN, min(config.SCORE_MAX, float(score)))  # clamp

    cache = _review_cache.get(key)
    if cache is None:  # cache miss (e.g. restart): detect once more
        img = faces.decode_image(path.read_bytes())
        found = faces.analyze_image(img) if img is not None else []
        cache = [{"embedding": f.embedding, "sex": f.sex, "age": f.age,
                  "is_male": f.is_male} for f in found]
        _review_cache[key] = cache

    if face_index < 0 or face_index >= len(cache):
        return {"status": "bad_index"}
    fc = cache[face_index]
    if config.skip_face(fc["sex"]):
        return {"status": "not_rateable"}

    label = "correction" if source == "public" else "admin"
    db.add_rating(filename, label, score, fc["sex"], fc["age"], fc["embedding"])
    total = db.count_ratings()
    trainer.maybe_retrain(total)
    # NOTE: the file is NOT moved here — so you can rate other faces in the
    # same photo. Call /api/admin/advance to archive it and move on.
    return {"status": "ok", "ratings": total}


@app.post("/api/admin/advance")
def admin_advance(filename: str = Form(...), source: str = Form("unrated"),
                  x_admin_token: str | None = Header(None)):
    """Archive the current photo (you're done with its faces) and move on.
    Unrated -> rated/ ; public uploads -> corrected/ . Subfolders preserved."""
    require_admin(x_admin_token)
    src_dir, dest_dir = _source_dirs(source)
    _review_cache.pop(_ckey(source, filename), None)
    path = _safe_relpath(src_dir, filename)
    if path is not None and path.exists():
        _move_preserving(path, src_dir, dest_dir)
    return {"status": "ok"}


# ---- admin: skip current photo ----------------------------------------
@app.post("/api/admin/skip")
def admin_skip(filename: str = Form(...), source: str = Form("unrated"),
               x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    src_dir, _ = _source_dirs(source)
    _review_cache.pop(_ckey(source, filename), None)
    path = _safe_relpath(src_dir, filename)
    if path is not None and path.exists():
        _move_preserving(path, src_dir, config.SKIPPED_DIR)
    return {"status": "ok"}


# ---- admin: upload training photos (req #8) ----------------------------
@app.post("/api/admin/upload")
async def admin_upload(files: list[UploadFile] = File(...),
                       x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    n = 0
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in config.ALLOWED_EXT:
            continue
        (config.UNRATED_DIR / _unique_name(f.filename)).write_bytes(await f.read())
        n += 1
    return {"status": "ok", "added": n}


# ---- admin: manual retrain (req #7) ------------------------------------
@app.post("/api/admin/retrain")
def admin_retrain(x_admin_token: str | None = Header(None)):
    require_admin(x_admin_token)
    res = trainer.train_now()
    model_mod.load_model()
    return res
