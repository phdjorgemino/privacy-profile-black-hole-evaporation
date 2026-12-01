#!/usr/bin/env python3
"""Regenerate every number and figure of the manuscript from the archive root."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def execute(arguments: list[str], environment: dict[str, str]) -> None:
    print("[run_all]", " ".join(arguments), flush=True)
    subprocess.run(arguments, cwd=ROOT, env=environment, check=True)


def write_manifest() -> None:
    paths = sorted(
        path
        for directory in (ROOT / "data", ROOT / "figures")
        for path in directory.rglob("*")
        if path.is_file()
    )
    paths.extend(sorted(ROOT.glob("*.py")))
    paths.extend(sorted((ROOT / "tests").glob("*.py")))
    paths.extend(sorted(ROOT.glob("requirements*.txt")))
    paths.extend(sorted(ROOT.glob("*.md")))
    paths.extend(sorted(p for p in (ROOT / "manuscript").rglob("*") if p.is_file()))
    paths.extend(sorted(p for p in (ROOT / "legacy").rglob("*") if p.is_file()))
    lines = []
    for path in sorted(set(paths)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    (ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smoke test with reduced grids/ensembles")
    parser.add_argument("--workers", type=int, default=4, help="processes for privacy_profile.py")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="refresh MANIFEST.sha256 after compiling the manuscript without rerunning simulations",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.manifest_only:
        write_manifest()
        print("[run_all] manifest refreshed", flush=True)
        raise SystemExit(0)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
    # Fixed single-threaded BLAS avoids machine-dependent oversubscription and
    # makes the recorded wall-clock behavior reproducible.
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    data = ROOT / ("data_quick" if args.quick else "data")
    figures = ROOT / ("figures_quick" if args.quick else "figures")
    data.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)

    q = ["--quick"] if args.quick else []
    # 1. greybody factors and inclusive species spectra (Sec. VI, App. D)
    execute([sys.executable, "greybody.py", "--output-dir", str(data)] + q, env)
    execute([sys.executable, "inclusive_h3.py", "--data-dir", str(data)], env)
    # 2. operational distinguishability of the carrier (Sec. VI C)
    execute([sys.executable, "carrier_metrics.py", "--data-dir", str(data)], env)
    # 3. privacy profile of finite channels: Haar, Clifford, brickwork depth (Sec. IV D)
    execute([sys.executable, "privacy_profile.py", "--output-dir", str(data),
             "--workers", str(args.workers)] + q, env)
    # 4. efficient decoders after the Page time (Sec. V C)
    execute([sys.executable, "decoders.py", "--output-dir", str(data),
             "--instances", "8" if args.quick else "64"], env)
    # 5. figures (vector PDF, 9 pt, black-and-white safe)
    execute([sys.executable, "plots.py", "--data-dir", str(data), "--figure-dir", str(figures)], env)
    # 6. independent checks of formulas, limits and stored numbers
    execute([sys.executable, "tests/test_formulas.py", "--data-dir", str(data)] + q, env)
    if not args.quick:
        write_manifest()
    print("[run_all] pipeline completed without failed checks", flush=True)
