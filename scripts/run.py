"""Start the studio on this computer: the web server plus one GPU worker.

    python scripts/run.py            then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys

from common import ROOT, reenter_venv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-worker", action="store_true", help="web server only")
    args = parser.parse_args()
    reenter_venv(__file__)

    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        print("The interface is not built yet: run `npm ci && npm run build` in frontend/.")

    import uvicorn

    from model3d.api import create_app

    # uvicorn hands a stop signal back after shutting down; turn it into a normal exit
    # so the worker below is always stopped too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "backend")}
    worker = None if args.no_worker else subprocess.Popen([sys.executable, "-m", "model3d.worker"], env=env)
    try:
        print(f"Model3D Studio: http://127.0.0.1:{args.port}")
        # Loopback only: there are no accounts, so the app must not be reachable from the network.
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        if worker:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()


if __name__ == "__main__":
    main()
