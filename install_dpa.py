"""Install DopingFlow's DPA runtime and prefetch both DPA model catalogs."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-gui", action="store_true", help="Install without GUI dependencies.")
    parser.add_argument("--no-download", action="store_true", help="Install dependencies only; download models on first use.")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    extras = "dpa4c" if args.no_gui else "dpa4c,gui"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", f".[{extras}]", "--pre",
         "--extra-index-url", "https://deepmodeling.github.io/deepmd-kit/simple"],
        cwd=root, check=True,
    )
    if not args.no_download:
        subprocess.run(
            [sys.executable, "-m", "dopingflow.dpa_models", "--all"],
            cwd=root, check=True,
        )


if __name__ == "__main__":
    main()
