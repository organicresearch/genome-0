"""All identities, conditions and splits. No source pictures or predictions needed."""

import hashlib, itertools, json
from pathlib import Path
import numpy as np

SEED = 26122351
DOMAINS = ("tiny", "draw", "cifar")
CLASSES = ("gelu", "relu", "sigmoid", "tanh")
UNKNOWN = ("leaky", "silu", "mixed", "linear")
SEEDS = [4027, 8191, 13007, 20011, 30011]
NETS = ["cnn", "wide", "dense", "rdense", "rcnn"]
NTRAIN = 384
NVAL = NTEST = 40
GRID = [list(r) for r in itertools.product(range(4), range(2), range(2), range(2))]


def uid(*args):
    return hashlib.sha256(json.dumps(args, separators=(",", ":")).encode()).hexdigest()


def seed(*args):
    return int(uid(SEED, *args)[:15], 16)


def plan():
    tasks = {}
    for domain, num, ncal in zip(DOMAINS, [200, 345, 100], [2, 4, 0]):
        ids = np.random.default_rng(seed("partition", domain)).permutation(num)
        for i, cl in enumerate(ids[: (num // 10) * 10].reshape(-1, 10)):
            role = (
                "repeat"
                if domain == "cifar"
                else "temperature"
                if i < ncal // 2
                else "threshold"
                if i < ncal
                else "confirm"
            )
            tasks[domain + str(i).zfill(2)] = dict(
                domain=domain, role=role, classes=cl.tolist(), matrix=0 <= i - ncal < 5
            )
    quartets = {}
    for role in ("temperature", "threshold", "confirm", "repeat"):
        keys = [k for k, t in tasks.items() if t["role"] == role]
        rng = np.random.default_rng(seed("conditions", role))
        n = 10 if role in ("temperature", "threshold") else 5
        draws = np.hstack(
            [rng.permutation(len(GRID)) for _ in range(1 + len(keys) * n // len(GRID))]
        )
        for t, k in enumerate(keys):
            for j in range(n):
                q = f"{k}-{j:02d}"
                quartet = dict(
                    task=k,
                    start=j,
                    weight=seed("weights", q),
                    bias=seed("bias", q),
                    schedule=seed("schedule", q),
                    grid=GRID[draws[t * n + j]],
                )
                quartets[q] = quartet
    return dict(
        tasks=tasks,
        quartets=quartets,
        seeds=SEEDS,
        seed=SEED,
        classes=CLASSES,
        unknown=UNKNOWN,
        domains=DOMAINS,
    )


def panels(d):
    ps = {"dev": [], "primary": [], "repeat": []}
    for q, b in d["quartets"].items():
        t = d["tasks"][b["task"]]
        ps[{"confirm": "primary", "repeat": "repeat"}.get(t["role"], "dev")].append(q)
        if t["matrix"]:
            for part in [
                "unknown",
                "zero",
                "random",
                "long",
                *["fixed-" + a for a in NETS[1:]],
                *["norm-" + a for a in NETS],
            ]:
                ps.setdefault(part, []).append(q)
    return ps


def encode(d):
    return (json.dumps(d, sort_keys=True, indent=1) + "\n").encode()


def read():
    data = plan()
    assert Path("locks/design.json").read_bytes() == encode(data)
    return data


if __name__ == "__main__":
    d = plan()
    assert len(d["tasks"]) == 64 and len(d["quartets"]) == 350
    assert len({v["weight"] for v in d["quartets"].values()}) == 350
    assert len({v["schedule"] for v in d["quartets"].values()}) == 350
    for domain in DOMAINS:
        x = [
            v
            for t in d["tasks"].values()
            if t["domain"] == domain
            for v in t["classes"]
        ]
        assert len(set(x)) == len(x)
    for name, thing in [("design", d), ("panels", panels(d))]:
        p = Path("locks/" + name + ".json")
        if p.exists():
            assert p.read_bytes() == encode(thing)
        else:
            p.write_bytes(encode(thing))
    print({k: 4 * len(v) for k, v in panels(d).items()})
    print(
        "Total trajectories",
        sum(4 * len(v) for k, v in panels(d).items()),
        "including long continuations",
    )
