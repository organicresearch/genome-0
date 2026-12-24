"""Select from fresh ZIP-derived rows alone. Historical inputs are never used for selection."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rebuild import digest, sha

BASE = Path(__file__).resolve().parents[1]
stems = ["cifar-large", "cifar-small", "usps", "mnist", "stl-small", "stl-large", "fashion"]
spec = json.loads((BASE / "pipeline/sources.json").read_text())


def source(k):
    with np.load(BASE / "receipts" / (k + ".npz"), allow_pickle=False) as q:
        m = json.loads(q["metadata"].tobytes())
        x = q["X"]
    assert m["source"] == spec[k] and sha(x) == m["summary"]
    assert x.shape == (m["total"], 70) and np.isfinite(x).all()
    return m, x


def snapshots(r):
    return [v for v in r["ckpt"] if v[4] == "ok"]


def sets(rows, large=False):
    seeds = set()
    tokens = set()
    for r in rows:
        seeds.add(r["seed"])
        tokens.update(h for v in (r["ckpt"] if large else snapshots(r)) for h in v[1:3] if h)
    return seeds, tokens


def components(rows):
    leader = list(range(len(rows)))
    first = {}
    counts = Counter()

    def root(i):
        while leader[i] != i:
            leader[i] = leader[leader[i]]
            i = leader[i]
        return i

    for i, r in enumerate(rows):
        for h in [r["seed"]] + [h for v in snapshots(r) for h in set(v[1:3])]:
            a, b = root(i), root(first.setdefault(h, i))
            leader[max(a, b)] = min(a, b)
            counts[h] += 1
    return [root(i) for i in range(len(rows))], counts


def run():
    out = BASE / "reconstructed"
    out.mkdir(exist_ok=True)
    ss = Counter()
    tt = Counter()
    for k in stems[2:]:
        s, t = sets(source(k)[0]["rows"])
        ss.update(s)
        tt.update(t)
    oldseed, oldmarks = sets(source(stems[0])[0]["rows"], True)
    smallseed, smallmarks = sets(source(stems[1])[0]["rows"])
    labels = []
    features = []
    trials = []
    groups = []
    sources = []
    results = {}
    assigned = set()
    with gzip.open(out / "census.csv.gz", "wt") as f:
        w = csv.writer(f)
        w.writerow(
            "source record trajectory group seed epoch activation init dropout optimizer lr decay file_sha flat_sha sorted_sha initial_sha role fit_index".split()
        )
        for k in stems:
            m, x = source(k)
            large = k == stems[0]
            small = k == stems[1]
            cl, freq = components(m["rows"])
            status = Counter()
            j = 0
            used = set()
            sel = []
            start = len(labels)
            for i, r in enumerate(m["rows"]):
                group = cl[i]
                z = r["ckpt"][0]
                tid = r["id"]
                seed = r["seed"]
                if large:
                    group, role = m["split"]["families"].get(tid, (-1, "inactive"))
                for e, a, b, file, why in r["ckpt"]:
                    take = why == "ok" and (not large or e > 0)
                    pos = ""
                    if large and e == 0 and why == "metrics":
                        why = "start"
                    if why == "ok":
                        if e == 0:
                            why = "start"
                        elif large:
                            why = "fit" if role == "train" else "old_" + role
                        elif z[4] != "ok" or oldmarks.intersection(z[1:3]):
                            why = "unclean_start"
                        elif seed in oldseed or a in oldmarks or b in oldmarks:
                            why = "prior"
                        elif small:
                            why = "repeat" if used.intersection((a, b)) else "fit"
                        elif max(freq[a], freq[b]) > 1:
                            why = "repeat"
                        elif (
                            seed in smallseed
                            or ss[seed] > 1
                            or any(h in smallmarks or tt[h] > 1 for h in (a, b, *z[1:3]))
                        ):
                            why = "cross_source"
                        elif e not in (1, 5, 10, 15, 20, 25):
                            why = "epoch"
                        else:
                            why = "fit"
                    if why == "fit":
                        assert take and a not in assigned
                        assigned.add(a)
                        sel.append(j)
                        used.update((a, b))
                        pos = len(labels)
                        features.append(x[j])
                        labels.append(("gelu", "relu", "sigmoid", "tanh").index(r["task"][0]))
                        trials.append(tid)
                        groups.append((k, group))
                        sources.append(k)
                    w.writerow(
                        [
                            k,
                            j if take else "",
                            tid,
                            group,
                            seed,
                            e,
                            *r["task"],
                            file,
                            a,
                            b,
                            z[1],
                            why,
                            pos,
                        ]
                    )
                    j += int(take)
                    status[why] += 1
            assert j == len(x) and sum(status.values()) == 26 * len(m["rows"])
            results[k] = dict(
                trials=len(m["rows"]),
                candidates=sum(status.values()),
                layout=m["layout"],
                stats=m["summary"],
                status=status,
                selection=digest(sel),
                training_trajectories=len(set(trials[start:])),
                groups=len(set(groups[start:])),
                classes=np.bincount(labels[start:], minlength=4).tolist(),
            )
            print(k, dict(status), flush=True)
    X = np.vstack(features)
    Y = np.asarray(labels, dtype="<i8")
    meta = dict(
        sources=results,
        records=len(Y),
        trajectories=len(set(trials)),
        linked=len(set(groups)),
        X=sha(X),
        Y=sha(Y),
        classes=np.bincount(Y).tolist(),
        archives_bytes=sum(a["size"] for a in spec.values()),
        slots=sum(r["candidates"] for r in results.values()),
    )
    print({k: v for k, v in meta.items() if k != "sources"})
    (out / "counts.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        out / "fit.npz",
        x=X,
        y=Y,
        group=np.unique(trials, return_inverse=True)[1],
        src=np.unique(sources, return_inverse=True)[1],
    )


if __name__ == "__main__":
    run()
