"""Render and pack one small scene using regular Python."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender", help="Blender executable or full path")
    args = parser.parse_args()
    executable = shutil.which(args.blender)
    if executable is None:
        parser.error("Blender not found. Pass --blender with the full executable path.")
    root = Path(__file__).resolve().parents[1]
    subprocess.run([
        executable, "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", "blender/render_dataset.py", "--",
        "--out", "data/test/raw", "--num", "1", "--res", "64",
        "--noisy-spp", "4", "--clean-spp", "64",
    ], cwd=root, check=True)
    subprocess.run([
        sys.executable, "blender/extract_passes.py", "--raw", "data/test/raw",
        "--out", "data/test/npz", "--preview", "1",
    ], cwd=root, check=True)
    print("Preview: " + str(root / "data/test/npz/scene00000_preview.png"))
    print("Columns: noisy | albedo | normal | OIDN | clean")


if __name__ == "__main__":
    main()
