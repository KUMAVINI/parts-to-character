# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 KUMAVINI
"""Sets up Character Studio on Windows, Linux or macOS. Run it with any Python 3.11 to 3.13:

    python install.py              Python packages, 2D models (about 6 GB), Rust engine
    python install.py --all        also the picture generator (SDXL, about 9 GB more)

Safe to run again. It writes only below this folder (.venv, models, bin)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*c):
    print(">", *c, flush=True); subprocess.run([str(x) for x in c], check=True, cwd=HERE)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--all", action="store_true"); a.add_argument("--no-models", action="store_true"); o = a.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 13): sys.exit("Please use Python 3.11, 3.12 or 3.13.")
    if not PY.exists(): run(sys.executable, "-m", "venv", HERE / ".venv")
    if subprocess.run([str(PY), "-m", "pip", "--version"], capture_output=True).returncode: run(PY, "-m", "ensurepip")
    if subprocess.run([str(PY), "-c", "import torch, torchvision"], capture_output=True).returncode:
        nvidia = shutil.which("nvidia-smi") and sys.platform != "darwin"
        run(PY, "-m", "pip", "install", "torch", "torchvision", *(["--index-url", "https://download.pytorch.org/whl/cu128"] if nvidia else []))
    run(PY, "-m", "pip", "install", "-r", HERE / "requirements.txt")
    if not o.no_models: run(PY, "download_models.py", *(["--all"] if o.all else []))
    cargo = shutil.which("cargo") or next((str(p) for p in (Path.home() / ".cargo/bin/cargo.exe", Path.home() / ".cargo/bin/cargo") if p.exists()), None)
    if not cargo: sys.exit("\nNearly done. The 3D engine is written in Rust: install Rust from https://rustup.rs and run this again.")
    run(cargo, "build", "--release", "-p", "sculta-image", "--manifest-path", HERE.parent / "Cargo.toml")
    name = {"win32": "sculta_image.dll", "darwin": "libsculta_image.dylib"}.get(sys.platform, "libsculta_image.so")
    (HERE / "bin").mkdir(exist_ok=True); shutil.copy2(HERE.parent / "target" / "release" / name, HERE / "bin" / name)
    print("\nReady. Start it with", "start.bat" if os.name == "nt" else "./start.sh")


if __name__ == "__main__":
    main()
