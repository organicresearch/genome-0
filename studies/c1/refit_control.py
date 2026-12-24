"""Isolated refit from the audited training matrix. No Modal, network or API access."""

import argparse, tempfile, sys, shutil, subprocess, os, json
from pathlib import Path
import numpy as np
from methods import filehash

ROOT = Path(__file__).resolve().parent


def run(target, reconstruction, all_fits, readers=False):
    if target.exists():
        raise FileExistsError("Choose a new working directory")
    target.mkdir(parents=True)
    for name in [
        "learn.py",
        "vote.py",
        "forest.py",
        "genome.py",
        "design.py",
        "methods.py",
        "classical.py",
        "recovery.safetensors.gz",
    ]:
        shutil.copyfile(ROOT / name, target / name)
    shutil.copytree(ROOT / "locks", target / "locks")
    # Supervised fitting has no access path in the copied work tree for the labels of the evaluation subjects.
    env = dict(
        os.environ,
        A=str(reconstruction.resolve()),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONPATH", None)

    def call(*args):
        subprocess.run([sys.executable, *args], cwd=target, check=True, env=env)

    if all_fits or readers:
        call("learn.py", "confirm", "plain")
    else:
        call("-c", 'import learn; learn.SEEDS=[4027]; learn.refit("confirm")')
    shutil.copytree(ROOT / "inputs/blind", target / "inputs/blind")
    call("vote.py", "fits")
    results = {}
    for p in (target / "stats/readers").glob("*.npz"):
        old = ROOT / "stats/readers" / p.name
        assert filehash(old) == json.loads(old.with_suffix(".json").read_text())["sha"]
        with np.load(p) as a, np.load(old) as b:
            assert set(a.files) == set(b.files)
            results[p.stem] = {
                k: dict(
                    n=len(a[k]),
                    same=int((a[k].argmax(1) == b[k].argmax(1)).sum()),
                    max_delta=float(np.max(np.abs(a[k] - b[k]))),
                )
                for k in a.files
            }
        print(p.stem, results[p.stem])
    assert len(results) == (30 if all_fits or readers else 2)
    (target / "comparison.json").write_text(
        json.dumps(results, sort_keys=True, indent=1)
    )
    if all_fits:
        # Keep archived data and fresh outputs separate. Never replace results if hardware changes a fit.
        shutil.copyfile(ROOT / "inputs/links.npz", target / "inputs/links.npz")
        for k in ("development", "evaluation"):
            shutil.copyfile(
                ROOT / f"stats/release-{k}.npz", target / f"stats/release-{k}.npz"
            )
        call("classical.py", "core", "ablate")
    print("Review hardware differences in", target / "comparison.json")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions disabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--reconstruction", type=Path, default=ROOT.parent / "reconstruction"
    )
    ap.add_argument("--all", action="store_true")
    ap.add_argument(
        "--readers",
        action="store_true",
        help="Check all 30 neural, forest and pooled reader fits without the classical suite",
    )
    args = ap.parse_args()
    run(args.output, args.reconstruction, args.all, args.readers)
