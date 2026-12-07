#!/usr/bin/env sh
cd "$(dirname "$0")"
rm -rf .venv
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py "$@"
