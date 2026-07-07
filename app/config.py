"""Central configuration.

The everyday, "nice to tweak" options live in ../settings.toml so you can edit
them in any text editor without touching code. Model internals (training
hyper-parameters, etc.) stay here. Edit settings.toml then restart, or click
"Reload settings" in the admin page.
"""
import os
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # very old Python: fall back to defaults only
    tomllib = None

# ---- Paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
SETTINGS_PATH = BASE_DIR / "settings.toml"

UNRATED_DIR = DATA_DIR / "unrated"                 # admin reviews these (req #6)
PUBLIC_UPLOAD_DIR = DATA_DIR / "uploaded_by_public"  # saved public uploads (req #12)
RATED_DIR = DATA_DIR / "rated"                     # archive of rated images
CORRECTED_DIR = DATA_DIR / "corrected"             # corrected public uploads
SKIPPED_DIR = DATA_DIR / "skipped"                 # skipped / no-face photos
FACES_CACHE_DIR = DATA_DIR / "faces"               # cached face crops

DB_PATH = DATA_DIR / "ratings.sqlite3"
HEAD_PATH = MODELS_DIR / "head.pt"                 # the model that learns YOUR taste
PRETRAINED_HEAD_PATH = MODELS_DIR / "head_pretrained.pt"  # optional public-dataset prior

for d in (DATA_DIR, MODELS_DIR, UNRATED_DIR, PUBLIC_UPLOAD_DIR,
          RATED_DIR, CORRECTED_DIR, SKIPPED_DIR, FACES_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Fixed model internals (advanced) ---------------------------------
MALE_SEX_LABEL = "M"           # InsightFace face.sex is 'M'/'F'
EMBED_DIM = 512                # ArcFace (buffalo_l) embedding size
TRAIN_EPOCHS = 400
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS = (256, 64)
DROPOUT = 0.3
SCORE_MIN, SCORE_MAX = 0.0, 10.0
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# ---- User-editable settings (loaded from settings.toml) ---------------
DEFAULTS = {
    "skip_gender": "male",            # "male" | "female" | "none"
    "queue_order": "random",          # "random" | "alphabetical"
    "retrain_every_n_ratings": 5,     # 0 = never auto-retrain
    "min_detection_confidence": 0.50, # 0.0-1.0
    "min_train_samples": 5,           # ratings needed before predicting
    "face_crop_margin": 0.35,         # 0.0-1.0
    "preview_max_side": 800,          # px, full-photo preview size in admin
    "admin_password": "",             # env var ADMIN_PASSWORD overrides this
}
SETTINGS = dict(DEFAULTS)

# These module-level names are read throughout the app; reload() updates them.
SKIP_GENDER = DEFAULTS["skip_gender"]
QUEUE_ORDER = DEFAULTS["queue_order"]
RETRAIN_EVERY_N_RATINGS = DEFAULTS["retrain_every_n_ratings"]
MIN_DET_SCORE = DEFAULTS["min_detection_confidence"]
MIN_TRAIN_SAMPLES = DEFAULTS["min_train_samples"]
FACE_CROP_MARGIN = DEFAULTS["face_crop_margin"]
PREVIEW_MAX_SIDE = DEFAULTS["preview_max_side"]
ADMIN_PASSWORD = "changeme"


def _apply():
    global SKIP_GENDER, QUEUE_ORDER, RETRAIN_EVERY_N_RATINGS, MIN_DET_SCORE
    global MIN_TRAIN_SAMPLES, FACE_CROP_MARGIN, PREVIEW_MAX_SIDE, ADMIN_PASSWORD
    SKIP_GENDER = str(SETTINGS["skip_gender"]).strip().lower()
    QUEUE_ORDER = str(SETTINGS["queue_order"]).strip().lower()
    RETRAIN_EVERY_N_RATINGS = int(SETTINGS["retrain_every_n_ratings"])
    MIN_DET_SCORE = float(SETTINGS["min_detection_confidence"])
    MIN_TRAIN_SAMPLES = int(SETTINGS["min_train_samples"])
    FACE_CROP_MARGIN = float(SETTINGS["face_crop_margin"])
    PREVIEW_MAX_SIDE = int(SETTINGS["preview_max_side"])
    # Environment variable always wins for the password (most secure).
    ADMIN_PASSWORD = (os.environ.get("ADMIN_PASSWORD")
                      or str(SETTINGS["admin_password"]) or "changeme")


def load_settings() -> dict:
    """(Re)read settings.toml, falling back to defaults for anything missing."""
    data = {}
    if tomllib is not None and SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "rb") as f:
                data = tomllib.load(f)
        except Exception as e:  # malformed file -> keep defaults, don't crash
            print(f"[settings] could not read settings.toml ({e}); using defaults")
    merged = dict(DEFAULTS)
    for k in DEFAULTS:
        if k in data:
            merged[k] = data[k]
    SETTINGS.clear()
    SETTINGS.update(merged)
    _apply()
    return SETTINGS


def skip_face(sex: str) -> bool:
    """True if a face of this sex should NOT be rated, per skip_gender."""
    if SKIP_GENDER == "male":
        return sex == "M"
    if SKIP_GENDER == "female":
        return sex == "F"
    return False  # "none" (or anything else): rate everyone


load_settings()
