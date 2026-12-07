@echo off
REM Deletes a broken virtual environment and builds a clean one. Run it from a normal window (not inside an activated venv).
cd /d "%~dp0"
if exist .venv rmdir /s /q .venv
py -3 -m venv .venv 2>nul || python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py %*
pause
