"""Rebuild from original pictures, or run an isolated CPU trial or local CUDA generation.
No hosted endpoint, Modal import, account or credential. Read REPRODUCE.md for inputs."""

import argparse, os, sys, shutil, tempfile, json
from pathlib import Path
import numpy as np
from methods import read_json, filehash, write_json

HERE = Path(__file__).resolve().parent
DOMS = ["tiny", "cifar", "draw"]


def banks(root):
    for k in DOMS:
        path = root / "media" / f"{k}.npz"
        m = read_json("inputs/" + k + ".json")
        if not path.exists():
            import media

            source = (
                root / {"tiny": "tiny.zip", "cifar": "cifar100", "draw": "quick"}[k]
            )
            if k != "draw":
                assert filehash(source) == m["source"]["sha256"]
            if k == "draw":
                (root / "inputs").mkdir(exist_ok=True)
                a = root / "inputs/shards.json"
                if a.exists():
                    assert filehash(a) == filehash(Path("inputs/shards.json"))
                else:
                    shutil.copyfile("inputs/shards.json", a)
            path.parent.mkdir(exist_ok=True)
            media.build(k, source, path.parent)
        with np.load(path) as d:
            if filehash(path) != m["archive"]:
                import media

                if media.sha(d["x"]) != m["sha"]:
                    raise ValueError(f"{k} decoded pixel hash mismatch")
                print(
                    k,
                    "pixel arrays agree but the byte archive differs. Keep as a separate environment.",
                )
                continue
        print(k, m["count"], "pixel bank matches byte for byte", flush=True)


def check(root):
    return {k: filehash(root / "media" / (k + ".npz")) for k in DOMS}


def verify_banks(root):
    import media

    ha = check(root)
    for k in DOMS:
        expected = read_json(f"inputs/{k}.json")
        with np.load(root / "media" / (k + ".npz")) as z:
            x = z["x"]
            assert media.sha(x) == expected["sha"]
            assert list(x.shape) == expected["shape"]
    return ha


def smoke(root):
    import audit_pixels

    with tempfile.TemporaryDirectory(prefix="g0-pixels-") as loc:
        audit_pixels.replay(root, Path(loc))
        r = read_json(Path(loc) / "pixels.json")
        assert r == read_json("analysis/pixels.json")
        print("Decoded pixel identities and cross-split checks match.")
        print(
            "CPU forecasts",
            [
                (x["q"], x["activation"], x["prediction_cpu"])
                for x in read_json(Path(loc) / "cpu-smoke.json")["rows"]
            ],
        )


def dry():
    import subjects, extended, tinyvit

    d = read_json("locks/batches.json")
    e = read_json("locks/extension.json")
    assert d == subjects.assignment() and e == extended.assignment()
    assert tinyvit.plan() == read_json("locks/vit.json")
    assert len(d) + len(e) == 27
    groups = {}
    phys = []
    for driver, tasks in [(subjects, d), (extended, e)]:
        for name, ids in tasks.items():
            r = read_json("runs/" + name + ".json")
            cfg = r["parts"][0]["cfg"]
            assert driver.config(name) == r["settings"]
            assert driver.sha(json.dumps(ids).encode()) == cfg["allocation"]
            assert cfg["subject"] == filehash(Path(driver.__file__)) and cfg[
                "design"
            ] == filehash(Path("design.py"))
            assert r["n"] == len(ids) * 4
            assert all(j["cfg"] == cfg for j in r["parts"])
            groups[name] = (driver, cfg)
            if name in ("dev", "base0", "base1", "base2", "base3") or name.startswith(
                "replicate-"
            ):
                phys.append(name)
    assert (
        sum(4 * len(s) for s in [*d.values(), *e.values()]) == 7400 and len(phys) == 11
    )
    print(
        "Plan matches 27 subject batches, 11 behavior batches and 8 transformer arms.",
        flush=True,
    )
    return groups, phys


def generate(root, names):
    import torch, tinyvit, transforms, policy_behavior

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Use the smoke mode on a CPU. Full generation uses a local NVIDIA CUDA runtime."
        )
    groups, beh = dry()
    hashes = verify_banks(root)
    choice = (
        ["dev", "base0", "base1", "base2", "base3"]
        if names == "core"
        else [*groups, "vit"]
        if names == "all"
        else names.split(",")
    )
    assert len(set(choice)) == len(choice) and set(choice) <= set(groups) | {"vit"}
    # Run in a new workspace and keep each result independent of the archive.
    if any((root / "subject" / k).exists() for k in choice) or (
        "vit" in choice and (root / "trans").exists()
    ):
        raise FileExistsError(
            "Existing subject destination. Use an empty replication directory."
        )
    log = {}
    for k in choice:
        if k == "vit":
            r = read_json("runs/vit.json")
            tinyvit.run({**r["cfg"], "banks": hashes}, root, lambda: None)
            q = read_json(root / "trans/report.json")
            log[k] = dict(
                identical_parts=sum(
                    a["sha"] == b["sha"] for a, b in zip(q["panels"], r["panels"])
                ),
                parts=8,
            )
        else:
            driver, cfg = groups[k]
            found = driver.run({**cfg, "banks": hashes}, root, lambda: None)
            expected = read_json("runs/" + k + ".json")
            log[k] = dict(
                n=found["n"],
                sha=found["sha"],
                byte_identity=expected["sha"] == found["sha"],
            )
            if k in beh:
                api = policy_behavior if k.startswith("replicate-") else transforms
                record = read_json("runs/behavior-" + k + ".json")
                api.run(
                    {**record["cfg"], "banks": hashes, "sha": found["sha"]},
                    root,
                    lambda: None,
                )
                log[k]["agreement_archive"] = (
                    filehash(root / f"behavior/{k}.npz") == record["sha"]
                )
        print(k, log[k], flush=True)
    out = root / ("comparison-" + names + ".json")
    if out.exists():
        raise FileExistsError(out)
    write_json(out, log)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions disabled")
    os.chdir(HERE)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "banks", "smoke", "subjects"])
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--panels", default="core")
    args = p.parse_args()
    if args.action == "plan":
        dry()
    else:
        if args.cache is None or not args.cache.is_dir():
            raise SystemExit("Specify the path to the input cache")
        root = args.cache.resolve()
        if args.action == "banks":
            banks(root)
        if args.action == "smoke":
            smoke(root)
        if args.action == "subjects":
            generate(root, args.panels)
