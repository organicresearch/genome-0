"""Reassemble private row and linked-group manifests from the previously rebuilt census."""

import csv, gzip, hashlib, json, os
from collections import Counter
from pathlib import Path
import numpy as np
from design import CLASSES
from learn import fit_data, sha, ROOT

D = Path(os.environ.get("A", ROOT.parents[1] / "reconstruction")) / "reconstructed"


def main():
    p = D / "census.csv.gz"
    x, y = fit_data()
    record = {}
    group = np.empty(len(y), dtype="i4")
    keys = {}
    hashes = []
    source = []
    ids = []
    ag = []
    seen = set()
    with gzip.open(p, "rt") as f:
        for r in csv.DictReader(f):
            if r["role"] != "fit":
                continue
            i = int(r["fit_index"])
            assert i == len(ids)
            k = r["source"]
            assert CLASSES[y[i]] == r["activation"] and r["flat_sha"] not in seen
            seen.add(r["flat_sha"])
            key = (k, r["group"])
            group[i] = keys.setdefault(key, len(keys))
            source.append(k)
            ids.append(r["trajectory"])
            hashes.append(r["flat_sha"])
            ag.append(
                (
                    r["epoch"],
                    r["init"],
                    r["dropout"],
                    r["optimizer"],
                    r["lr"],
                    r["decay"],
                )
            )
            record.setdefault(k, []).append(
                (r["trajectory"], int(r["epoch"]), r["flat_sha"])
            )
    assert len(keys) == 13740 and len(set(ids)) == 13864 and len(ids) == len(y)
    dest = ROOT / "inputs" / "index"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        ROOT / "inputs" / "links.npz",
        group=group,
        trajectory=np.array(ids, dtype="S64"),
        source=np.array(source),
        hashes=np.array(hashes, dtype="S64"),
        metadata=np.array(ag),
    )
    srcs = json.load(open("inputs/sources.json"))
    log = {}
    pos = 0
    for k, rows in record.items():
        q = dest / (k + ".npz")
        n = len(rows)
        a = slice(pos, pos + n)
        assert all(t == k for t in source[a])
        np.savez_compressed(
            q,
            prefix=np.array(ids[a], dtype="S64"),
            epoch=np.array([r[1] for r in rows]),
            hashes=np.array(hashes[a], dtype="S64"),
        )
        log[k] = dict(
            start=pos,
            n=n,
            sha=sha(q.read_bytes()),
            x=sha(x[a]),
            y=sha(y[a]),
            groups=len(set(group[a])),
            trajectories=len(set(ids[a])),
        )
        pos += n
    assert pos == 121240
    print(log.keys(), pos, len(keys))
    np.savez_compressed(ROOT / "inputs" / "supervision.npz", y=y)
    (ROOT / "locks" / "lineage.json").write_text(
        json.dumps(
            dict(
                census=sha(p.read_bytes()),
                links=sha((ROOT / "inputs" / "links.npz").read_bytes()),
                y=sha((ROOT / "inputs" / "supervision.npz").read_bytes()),
                index=log,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
