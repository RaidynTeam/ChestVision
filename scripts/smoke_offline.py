"""Run a local CLI with Python network connections blocked."""
from pathlib import Path
import runpy
import sys


def offline(event, arguments):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise RuntimeError(f"Network blocked during offline validation: {event}")


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "segment_lungs.py"
sys.addaudithook(offline)
sys.argv[0] = str(SCRIPT)
runpy.run_path(str(SCRIPT), run_name="__main__")
