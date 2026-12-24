"""Post hoc restriction based only on category names in the earlier picture banks."""

import json, csv, numpy as np
from pathlib import Path
from methods import ci, write_json


def main():
    old = set(json.loads(Path("historical/categories.json").read_text())["categories"])
    fresh = json.loads(Path("inputs/draw.json").read_text())["classes"]
    primary = {
        k
        for k, t in json.loads(Path("locks/design.json").read_text())["tasks"].items()
        if t["role"] == "confirm"
    }
    shared = {
        k: sorted({r["label"] for r in fresh if r["task"] == k} & old)
        for k in sorted(primary)
        if k.startswith("draw")
    }
    keep = {k for k, v in shared.items() if not v}
    rows = list(csv.DictReader(open("analysis/primary-cases.csv")))
    result = {
        "draw_names_in_allocation": len(old),
        "draw_shared": sum(map(len, shared.values())),
        "shared_by_task": shared,
    }
    for key, allowed in [
        ("novel_category_draw", keep),
        ("overlap_draw", set(shared) - keep),
        ("sensitivity", primary - set(shared) | keep),
    ]:
        samples = [r for r in rows if r["task"] in allowed]
        t = np.array([r["task"] for r in samples])
        g, h = [
            np.array([int(r[col] == r["activation"]) for r in samples])
            for col in ["genome", "forest"]
        ]
        d = 100 * (g - h)
        result[key] = dict(
            n=len(t),
            tasks=len(set(t)),
            hits=[g.sum(), h.sum()],
            delta=d.mean(),
            interval=ci(t, d),
        )
    write_json("analysis/exposure.json", result)
    print({k: v for k, v in result.items() if k != "shared_by_task"})


if __name__ == "__main__":
    main()
