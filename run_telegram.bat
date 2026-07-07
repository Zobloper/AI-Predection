@echo off
REM ---- Telegram bot launcher (Windows) ------------------------------
REM Get a token from BotFather. Paste it below (or set it in your shell).
REM If you ever leak it, run /revoke in BotFather and replace it here.
set TELEGRAM_BOT_TOKEN=PASTE_YOUR_TOKEN_HERE

REM Optional: only let specific chat IDs use the bot (comma-separated).
REM set TELEGRAM_ALLOWED_CHAT_IDS=11111111

call .venv\Scripts\activate
python -m app.telegram_bot
pause
