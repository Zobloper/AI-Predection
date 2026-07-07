@echo off
REM ---- Photo Rater launcher (Windows) -------------------------------
REM Change this password before exposing the app anywhere.
set ADMIN_PASSWORD=changeme

call .venv\Scripts\activate
REM host 0.0.0.0 makes it reachable on your LAN / through a reverse proxy.
REM Public page: http://localhost:8000/     Admin: http://localhost:8000/admin
uvicorn app.main:app --host 0.0.0.0 --port 8000
pause
