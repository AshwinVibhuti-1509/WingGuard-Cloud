@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=%USERPROFILE%\Downloads\WingGuard-R5-Unified-Evaluation\WingGuard-R5\.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=C:\WingGuard\WingGuard-R5\.venv\Scripts\python.exe"
if exist "%PY%" goto run
echo Enter the full path of the existing R5 folder containing .venv, without quotes:
set /p "R5=R5 folder: "
set "PY=%R5%\.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
:run
"%PY%" -c "import fastapi,uvicorn,numpy,scipy" || goto fail
echo Open http://127.0.0.1:8015/ when the server reports startup complete.
echo Keep this window open; Ctrl+C stops the server.
"%PY%" review.py
pause
exit /b
:fail
echo Existing R5 Python environment not found. Run setup in R5 or create a local .venv using requirements.txt.
pause
exit /b 1
