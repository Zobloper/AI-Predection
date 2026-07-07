"""Optional Telegram bot. Send it a photo, it replies with the score using the
SAME trained model as the web app (it reads models/head.pt from disk and
reloads automatically when you retrain).

Run it as a SECOND process alongside the web server:

    set TELEGRAM_BOT_TOKEN=your_token_from_BotFather
    set ADMIN_PASSWORD=...                       (not needed by the bot)
    python -m app.telegram_bot

The token is read from the environment — never hardcode it in a file.
Optionally restrict who can use it:
    set TELEGRAM_ALLOWED_CHAT_IDS=11111111,22222222
(leave unset to allow anyone who finds the bot).

Photos sent to the bot are saved to data/uploaded_by_public/ just like web
uploads, so you can pull them into the admin queue and rate/correct them.
"""
from __future__ import annotations
import os
import time
import uuid

import requests

from . import config, db, faces, model as model_mod

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
API = f"https://api.telegram.org/bot{TOKEN}"
ALLOWED = {s.strip() for s in os.environ.get("TELEGRAM_ALLOWED_CHAT_IDS", "").split(",") if s.strip()}

HELP = ("Send me a photo and I'll rate it from 0 to 10.\n"
        "Males aren't rated. Photos are kept for training.")

_head_mtime = None


def _maybe_reload_model():
    """Pick up a freshly retrained model without restarting the bot."""
    global _head_mtime
    try:
        m = config.HEAD_PATH.stat().st_mtime
    except FileNotFoundError:
        m = None
    if m != _head_mtime:
        model_mod.load_model()
        _head_mtime = m


def _send(chat_id, text):
    try:
        requests.post(f"{API}/sendMessage", json={"chat_id": chat_id, "text": text}, timeout=20)
    except Exception:
        pass


def _bar(score: float) -> str:
    filled = int(round(score))
    return "█" * filled + "░" * (10 - filled)


def _download(file_id: str) -> bytes | None:
    r = requests.get(f"{API}/getFile", params={"file_id": file_id}, timeout=20).json()
    if not r.get("ok"):
        return None
    path = r["result"]["file_path"]
    url = f"https://api.telegram.org/file/bot{TOKEN}/{path}"
    return requests.get(url, timeout=30).content


def _process_photo(chat_id, file_id):
    _maybe_reload_model()
    data = _download(file_id)
    if not data:
        _send(chat_id, "Couldn't download that photo. Try again.")
        return

    # Keep the upload for later training / correction (same as the web page).
    name = f"tg_{int(time.time())}_{uuid.uuid4().hex[:8]}.jpg"
    (config.PUBLIC_UPLOAD_DIR / name).write_bytes(data)

    img = faces.decode_image(data)
    if img is None:
        _send(chat_id, "Couldn't read that image.")
        return

    found = faces.analyze_image(img)
    if not found:
        _send(chat_id, "No face detected in this photo.")
        return

    n = len(found)
    lines = []
    for i, f in enumerate(found):
        label = f"Face {i + 1}: " if n > 1 else ""
        if config.skip_face(f.sex):
            kind = "male" if f.sex == "M" else "female"
            lines.append(f"{label}{kind} — not rated")
            continue
        s = model_mod.predict(f.embedding)
        if s is None:
            lines.append(f"{label}model not trained yet — rate some photos in admin first")
        else:
            lines.append(f"{label}{s:.1f}/10\n{_bar(s)}")
    _send(chat_id, "\n".join(lines))


def main():
    if not TOKEN:
        raise SystemExit("Set the TELEGRAM_BOT_TOKEN environment variable first.")
    db.init_db()
    model_mod.load_model()
    print("Telegram bot running. Press Ctrl+C to stop.")

    offset = None
    while True:
        try:
            resp = requests.get(
                f"{API}/getUpdates",
                params={"timeout": 50, "offset": offset},
                timeout=60,
            ).json()
        except Exception:
            time.sleep(3)
            continue

        for upd in resp.get("result", []):
            offset = upd["update_id"] + 1
            msg = upd.get("message") or upd.get("edited_message")
            if not msg:
                continue
            chat_id = msg["chat"]["id"]

            if ALLOWED and str(chat_id) not in ALLOWED:
                _send(chat_id, "Not authorized.")
                continue

            if "photo" in msg:
                # photo is a list of sizes; the last one is the largest.
                _process_photo(chat_id, msg["photo"][-1]["file_id"])
            else:
                _send(chat_id, HELP)


if __name__ == "__main__":
    main()
