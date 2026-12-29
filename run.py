"""CellSight launcher - one command:   python run.py
Fetches data, trains (first run only), starts the server and opens your browser.
  --full         full model comparison (8+ candidates, slower; default is a quick 3-model run)
  --retrain      ignore existing artifacts and train again
  --port 8000    --no-browser    --strict-data (fail instead of using the labelled scikit-learn fallback)"""
import argparse
import os
import sys
import threading
import webbrowser


def main():
    import importlib, traceback
    broken = []
    for mod in ("numpy", "pandas", "sklearn", "joblib"):  # matplotlib is optional (only used for PNG figures)
        try:
            importlib.import_module(mod)
        except Exception as e:  # ImportError, DLL load failures, version clashes...
            broken.append((mod, e))
            print(f"\n[!] Could not import '{mod}': {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
    if broken:
        pip_names = {"sklearn": "scikit-learn"}
        names = " ".join(pip_names.get(m, m) for m, _ in broken)
        text = " ".join(str(e) for _, e in broken)
        mixed = any(t in text for t in ("cp3", "incompatible", "_multiarray_umath", "__check_build", "DLL load failed"))
        if mixed:
            sys.exit(
                "\n>>> Your virtual environment looks CORRUPTED or built for a different Python version "
                f"(you are running Python {sys.version.split()[0]}).\n"
                "    Delete it and create a fresh one (do this once, with the environment deactivated):\n"
                "      deactivate\n      Remove-Item -Recurse -Force .venv      (Windows PowerShell)   |   rm -rf .venv   (Mac/Linux)\n"
                "      python -m venv .venv\n      .venv\\Scripts\\activate           (Windows)   |   source .venv/bin/activate   (Mac/Linux)\n"
                "      python -m pip install -r requirements.txt\n      python run.py\n"
                "    Or simply run fix-env.bat (Windows) / ./fix-env.sh (Mac/Linux).")
        sys.exit("\nFix: python -m pip install --upgrade --force-reinstall " + names +
                 "\nIf that does not help, send the error printed above (and `python --version`).")
    from app.server import Engine, serve

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--strict-data", action="store_true")
    ap.add_argument("--api-key", default=None, help="require this key (header X-API-Key) for all data endpoints; or set CELLSIGHT_API_KEY")
    a = ap.parse_args()

    engine = Engine(full=a.full, allow_fallback=not a.strict_data, api_key=a.api_key)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"\n  WARNING: listening on {a.host}. CellSight has no TLS and no user accounts; "
              + ("an API key is set." if engine.api_key else "anyone who can reach this port can use it. Use --api-key and put it behind HTTPS (e.g. a reverse proxy).") + "\n")
    engine.bootstrap(force=a.retrain)
    try:
        srv = serve(engine, a.host, a.port)
    except OSError:
        sys.exit(f"Port {a.port} is busy. Try:  python run.py --port {a.port + 1}")
    url = f"http://{a.host}:{a.port}"
    print(f"\n  CellSight is running at {url}   (Ctrl+C to stop)\n"
          + ("" if engine.predictor else "  First run: training the model - the page shows live progress.\n"))
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
