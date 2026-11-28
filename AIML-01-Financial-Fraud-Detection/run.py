"""FRAUDWATCH AI launcher (Windows / Linux / macOS).

    python run.py setup      # generate dataset, train model, seed database (first time only)
    python run.py            # start API (8000) + dashboard (8501)
    python run.py api        # API only
    python run.py dashboard  # dashboard only
    python run.py test       # run the test-suite
    python run.py reset      # delete the SQLite database and re-seed it
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
PY = sys.executable


def sh(*args) -> int:
    return subprocess.call([PY, *args], cwd=ROOT)


def models_loadable() -> bool:
    """Pickles can break across library versions; if so we simply retrain on this machine."""
    import pickle
    import joblib
    from src.config import MODELS_DIR
    try:
        joblib.load(MODELS_DIR / "model.joblib")
        with open(MODELS_DIR / "warm_state.pkl", "rb") as fh:
            pickle.load(fh)
        return True
    except Exception as exc:
        print(f">> Existing model files cannot be loaded here ({type(exc).__name__}); they will be retrained.")
        return False


def setup(force: bool = False):
    from src.config import DATASET_PATH, MODELS_DIR
    if force or not DATASET_PATH.exists():
        print(">> Generating SYNTHETIC dataset ...")
        if sh("-m", "src.data.generate"):
            sys.exit("dataset generation failed")
    if force or not (MODELS_DIR / "model.joblib").exists() or not (MODELS_DIR / "warm_state.pkl").exists() or not models_loadable():
        print(">> Training models (about 1-2 minutes on CPU) ...")
        if sh("-m", "src.training.train"):
            sys.exit("training failed")
    print(">> Seeding database ...")
    if sh("scripts/bootstrap_db.py"):
        sys.exit("bootstrap failed")
    print(">> Setup complete. Start with: python run.py")


def wait_for_api(host: str, port: int, timeout: int = 90):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    print(">> Warning: API did not answer /health within 90 s; starting the dashboard anyway.")


def serve(api: bool = True, dash: bool = True):
    from src.config import API_HOST, API_PORT, DB_PATH, MODELS_DIR
    if not (MODELS_DIR / "model.joblib").exists() or not (MODELS_DIR / "warm_state.pkl").exists() or not models_loadable():
        setup()
    elif not DB_PATH.exists():
        sh("scripts/bootstrap_db.py")
    procs = []
    try:
        if api:
            procs.append(subprocess.Popen([PY, "-m", "uvicorn", "backend.api.main:app", "--host", API_HOST, "--port", str(API_PORT)], cwd=ROOT))
            wait_for_api(API_HOST, API_PORT)
        if dash:
            procs.append(subprocess.Popen([PY, "-m", "streamlit", "run", "app/dashboard/main.py", "--server.port", "8501",
                                           "--server.headless", "true"], cwd=ROOT))
        print(f"\n  API       : http://{API_HOST}:{API_PORT}   (Swagger: /docs)\n  Dashboard : http://localhost:8501\n  Ctrl+C to stop\n")
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "setup":
        setup(force="--force" in sys.argv)
    elif cmd == "api":
        serve(True, False)
    elif cmd == "dashboard":
        serve(False, True)
    elif cmd == "test":
        sys.exit(sh("-m", "pytest", "-q", *sys.argv[2:]))
    elif cmd == "reset":
        sys.exit(sh("scripts/bootstrap_db.py", "--reset"))
    else:
        serve()


if __name__ == "__main__":
    main()
