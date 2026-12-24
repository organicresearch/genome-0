"""Replay model tests, fits' output analysis and plot generation. No network, no retraining."""

import argparse, csv, hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
C1 = BASE / "c1"
ENV = {
    k: v
    for k, v in os.environ.items()
    if k in ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "WINDIR", "LANG")
}
ENV.update(
    OMP_NUM_THREADS="2",
    VECLIB_MAXIMUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)


def run(cwd, *args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-EsB", *args], env=ENV, cwd=cwd, check=True)


def check(actual, expected):
    if isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            check(a, b)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in actual:
            check(actual[k], expected[k])
    elif actual != expected:
        assert np.isclose(float(actual), float(expected), atol=1.0e-8, rtol=1.0e-8), (
            actual,
            expected,
        )


def compare(base):
    count = 0
    for f in (base / "analysis").iterdir():
        reference = C1 / "analysis" / f.name
        assert reference.exists(), f.name
        if f.read_bytes() != reference.read_bytes():
            if f.suffix == ".json":
                check(json.loads(f.read_bytes()), json.loads(reference.read_bytes()))
            elif f.suffix == ".csv":

                def read(p):
                    with p.open(newline="") as inp:
                        return list(csv.DictReader(inp))

                check(read(f), read(reference))
            else:
                raise AssertionError(f.name)
        count += 1
    print("Matched", count, "regenerated analysis files.", flush=True)
    for k in ["core", "19850", "121240"]:
        name = f"stats/predictions-{k}.npz"
        with (
            np.load(C1 / name, allow_pickle=False) as r,
            np.load(base / name, allow_pickle=False) as v,
        ):
            assert set(v.files) == set(r.files)
            for key in r.files:
                np.testing.assert_array_equal(v[key], r[key])


def extract(work):
    with zipfile.ZipFile(C1 / "fit-predictions.zip") as z:
        for m in z.infolist():
            f = Path(m.filename)
            assert f.parent in (
                Path("stats/classical"),
                Path("stats/readers"),
            ) and f.suffix in (".npz", ".json")
            assert m.file_size <= 2**20
            (work / f.parent).mkdir(parents=True, exist_ok=True)
            with (work / f).open("xb") as out:
                out.write(z.read(m))
    for p in (work / "stats").glob("*/*.json"):
        if p.parent.name not in ("classical", "readers"):
            continue
        h = hashlib.sha256(p.with_suffix(".npz").read_bytes()).hexdigest()
        assert h == json.loads(p.read_bytes())["sha"], p.name


def verify(work, dest):
    root = work / "c1"
    root.mkdir()
    for p in C1.glob("*.py"):
        shutil.copyfile(p, root / p.name)
    for k in ["locks", "stats", "outputs/truth", "runs"]:
        shutil.copytree(C1 / k, root / k)
    (root / "analysis").mkdir()
    release = BASE.parent / "recovery.safetensors.gz"
    assert (
        hashlib.sha256(release.read_bytes()).hexdigest()
        == "8cef6bd898581b6036d77f6ecbf17d3ffb8999a1b3b018e040026e3d8cfa58d6"
    )
    shutil.copyfile(release, root / release.name)
    extract(root)
    for args in [
        ["tests.py"],
        ["test_vit.py"],
        ["regenerate.py", "plan"],
        ["primary.py"],
        ["comparisons.py", "core", "19850", "121240"],
    ]:
        run(root, *args)
    compare(root)
    for k in C1.joinpath("analysis").iterdir():
        if not (root / "analysis" / k.name).exists():
            shutil.copyfile(k, root / "analysis" / k.name)
    for folder in ["data", "figures"]:
        (work / "source" / folder).mkdir(parents=True)
    for s in ["paperfig.py", "appendtab.py", "curvefig.py", "transferfig.py"]:
        run(root, s)
    diagram = subprocess.check_output(
        [sys.executable, "-I", "-B", str(BASE / "n2/figure.py")], env=ENV
    )
    assert diagram.count(b"circle[radius=") == 21  # Includes the legend.
    (work / "source/figures/n2-pairs.tex").write_bytes(diagram)
    outputs = list((work / "source").rglob("*.tex"))
    assert len(outputs) > 10
    if dest:
        shutil.copytree(work / "source", dest)
    print("Regenerated", len(outputs), "TeX data tables and graphics.", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--figures", type=Path, help="Copy generated display files into a new directory"
    )
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="g0-replay-") as tmp:
        verify(Path(tmp), args.figures)
    print("PASS")
