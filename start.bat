@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe ( .venv\Scripts\python.exe -c "import numpy, sklearn" 2>nul || ( echo Existing .venv is broken - rebuilding... & rmdir /s /q .venv ) )
if not exist .venv ( py -3 -m venv .venv 2>nul || python -m venv .venv )
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt
python run.py %*
pause
