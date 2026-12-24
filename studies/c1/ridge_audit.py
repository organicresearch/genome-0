"""Compare the independently repeated local ridge fits with the recorded Linux fits.
Only this evaluation step reads the true activation. No fit or selection is done here.
"""

import csv
import json
import numpy as np
from pathlib import Path
from methods import csvout, filehash, truth


def compare():
    folder = Path("stats/ridge-replay")
    rec = json.loads((folder / "comparison.json").read_text())
    y = truth("evaluation")
    take = np.flatnonzero(y["role"] == "confirm")
    target = y["a"][take]
    assert len(take) == 960
    rows = []
    for name, check in rec.items():
        n, method = name.split("-", 1)
        assert n in {"19850", "121240"}
        key = f"{method}-ridge"
        file = folder / (name + "-ridge.npz")
        assert filehash(file) == check["scores_sha256"]
        log = json.loads(Path(f"runs/heads-{n}.json").read_text())
        saved = Path(f"stats/heads-{n}.npz")
        assert filehash(saved) == log["sha"]
        with np.load(file) as now, np.load(saved) as old:
            a = old[key].argmax(1)
            b = now["scores"].argmax(1)
            assert len(a) == len(b) == 1400
            assert (a == b).sum() == check["ridge_equal_argmax"]
        reference = next(
            r
            for r in csv.DictReader(open(f"analysis/benchmarks-{n}.csv"))
            if r["method"] == "ridge-" + method
        )
        u, v = a[240:][take], b[240:][take]
        n1 = int((u == target).sum())
        n2 = int((v == target).sum())
        assert n1 == float(reference["mean_hits"])
        rows.append(
            dict(
                n=n,
                method=method,
                **check["equal_hashes"],
                agreements=int((b == a).sum()),
                all_cases=len(a),
                primary_cases=len(u),
                changed=int((u != v).sum()),
                original_hits=n1,
                cpu_hits=n2,
                delta_points=100 * (n2 - n1) / len(u),
            )
        )
    assert len(rows) == 14
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions disabled")
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    output = Path("analysis/ridge-platform.csv")
    rows = compare()
    if ap.parse_args().write:
        csvout(output, rows)
    with output.open() as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in r.items()} for r in rows
        ]
    print(
        "Ridge across environments",
        sum(r["agreements"] for r in rows),
        "/",
        sum(r["all_cases"] for r in rows),
        "matching decisions,",
        sum(r["changed"] for r in rows),
        "changed primary decisions, largest absolute score change",
        max(abs(r["delta_points"]) for r in rows),
        "points",
    )
