"""Preflight for regenerated files. Read archived digests only from the release."""

import argparse
import hashlib
import json
from pathlib import Path

RELEASE = Path(__file__).resolve().parent


def record(path):
    return json.loads((RELEASE / "c1" / path).read_bytes())


def check(study, *, theta=False):
    files = {}
    cohorts = record("locks/lineage.json")["index"]
    for source, index in cohorts.items():
        entry = record(f"runs/extract-{source}.json")
        files[f"inputs/index/{source}.npz"] = index["sha"]
        files[f"inputs/rep/{source}.npz"] = entry["features"]
    for part, item in record("locks/custody.json")["reader"].items():
        files[f"inputs/blind/{part}.npz"] = item["blind"]
    if theta:
        for source in [*cohorts, "development", "evaluation"]:
            files[f"inputs/prior/{source}.npz"] = record(f"runs/prior-{source}.json")[
                "sha"
            ]
    for line in (RELEASE / "n2/C1.sha256").read_text().splitlines():
        h, name = line.split("  ")
        files[name] = h
    errors = []
    for name, expected in sorted(files.items()):
        p = study / name
        if not p.is_file():
            errors.append("missing " + name)
            continue
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                errors.append("digest differs " + name)
    if errors:
        raise SystemExit("Cannot replay with these inputs.\n" + "\n".join(errors))
    print(f"Verified {len(files)} rebuilt inputs against the published records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("c1", type=Path, help="Rebuilt c1 directory")
    parser.add_argument(
        "--theta",
        action="store_true",
        help="Also check the encoder inputs to the supervised heads",
    )
    args = parser.parse_args()
    check(args.c1, theta=args.theta)
