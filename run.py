"""CellSight launcher - one command:   python run.py
Fetches data, trains (first run only), starts the server and opens your browser.
  --full         full model comparison (9 candidates, slower; default is a quick 3-model run)
  --retrain      ignore existing artifacts and train again
  --port 8000    --no-browser    --strict-data (fail instead of using the labelled scikit-learn fallback)"""
import argparse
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
        names = " ".join(m for m, _ in broken)
        sys.exit("\nFix: pip install --upgrade --force-reinstall " + names +
                 "\nIf that does not help, send the error printed above (and `python --version`).")
    from app.server import Engine, serve

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--strict-data", action="store_true")
    a = ap.parse_args()

    engine = Engine(full=a.full, allow_fallback=not a.strict_data)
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
