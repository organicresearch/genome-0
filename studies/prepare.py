"""Build a new, disposable workspace for the full reproduction. No network calls."""

from pathlib import Path
import argparse, shutil, json, hashlib
from reproduce import BASE, extract


def copy(source, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, dest)


def prepare(root):
    if root.exists() or root.is_relative_to(BASE.parent):
        raise FileExistsError("Specify a new directory outside the checkout")
    root.mkdir(parents=True)
    study = root / "c1"
    lineage = root / "reconstruction"
    for folder in ("pipeline", "expected"):
        shutil.copytree(BASE / "lineage" / folder, lineage / folder)
    for folder in ("reconstructed", "archives", "receipts"):
        (lineage / folder).mkdir()
    for k in ["cifar10", "cifar100"]:
        for ext in ["csv", "safetensors"]:
            name = k + "." + ext
            copy(BASE.parent / "benchmarks" / name, lineage / "panels" / name)
    for k in ["c1", "n2"]:
        shutil.copytree(
            BASE / k,
            root / k,
            ignore=shutil.ignore_patterns(
                "*.pyc", "__pycache__", "*.zip", "*.ruff_cache"
            ),
        )
    extract(study)
    for target in (study, lineage):
        copy(
            BASE.parent / "recovery.safetensors.gz", target / "recovery.safetensors.gz"
        )
    assert not (study / "inputs/blind").exists()
    print(
        "Workspace ready. Set A to the absolute path to reconstruction before running c1 code."
    )


def check(path, digest):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(
            f"{path.name} diverged from the archived result. Keep the new results separate."
        )


def import_records(root, cache):
    # Verify all files before copying. Record any hardware divergences outside this historical replay.
    c = root / "c1"
    jobs = []
    names = list(json.loads((c / "locks/batches.json").read_bytes())) + list(
        json.loads((c / "locks/extension.json").read_bytes())
    )
    for k in names:
        r = json.loads((c / "runs" / (k + ".json")).read_bytes())
        jobs.append(
            (cache / "subject" / k / "all.npz", c / "outputs" / (k + ".npz"), r["sha"])
        )
        p = c / "runs" / ("behavior-" + k + ".json")
        if p.exists():
            jobs.append(
                (
                    cache / "behavior" / (k + ".npz"),
                    c / "outputs/behavior" / (k + ".npz"),
                    json.loads(p.read_bytes())["sha"],
                )
            )
    for r in json.loads((c / "runs/vit.json").read_bytes())["panels"]:
        jobs.append(
            (
                cache / "trans" / (r["k"] + ".npz"),
                c / "stats/vit" / (r["k"] + ".npz"),
                r["sha"],
            )
        )
    assert len(jobs) == 46
    for src, dst, h in jobs:
        check(src, h)
        if dst.exists():
            check(dst, h)
    for src, dst, h in jobs:
        if not dst.exists():
            copy(src, dst)
    print("All 27 subject, 11 intervention and 8 transformer files matched.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--import-records",
        type=Path,
        metavar="G0_CACHE",
        help="After full generation, verify and place new subject outputs",
    )
    a = p.parse_args()
    root = a.directory.resolve()
    if a.import_records:
        import_records(root, a.import_records.resolve())
    else:
        prepare(root)
