"""Offline evidence audit. Requires only Python 3.12 and NumPy. Run without -O."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse, csv, gzip, hashlib, json, re, subprocess, sys
import numpy as np

BASE = Path(__file__).resolve().parent
C = BASE / "c1"
N = BASE / "n2"
OUT = N / "outcomes"
ARMS = ["plain", "center", "rms", "full"]
CLASSES = ["gelu", "relu", "sigmoid", "tanh"]
SEEDS = [4027, 8191, 13007, 20011, 30011]


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def close(x, y):
    assert abs(float(x) - float(y)) < 1e-7, (x, y)


def manifests():
    count = 0
    for s in (BASE / "CONTENTS.sha256").read_text().splitlines():
        h, k = s.split("  ", 1)
        assert sha(BASE / k) == h, k
        count += 1
    print(count, "file checksums match.", flush=True)


def registration():
    first = (N / "Registration.md").read_text()
    assert first.startswith((N / "PLAN.md").read_text())
    hashes = dict((k, v) for v, k in re.findall(r"^([0-9a-f]{64})  (.+)$", first, re.M))
    tasks = read(N / "tasks.json")
    assert hashes.pop("decoded bank in C order") == tasks["bank"]
    assert hashes.pop("selected membership per sources.py") == tasks["membership"]
    for k, h in hashes.items():
        assert sha(N / k) == h, k
    assert len(hashes) == 14
    m = read(N / "audit.json")
    lock = read(N / "signed.json")
    assert m["settings"]["bank"] == tasks["bank"]
    assert m["rows"] == 1600 and m["starts"] == 100 and m["block_size"] == 16
    assert m["features"] == lock["features"] and sha(N / "key.npz") == m["key"]
    assert sha(N / "predictions.npz") == lock["predictions"]
    assert (
        sha(N / "probe-lock.json") == lock["probes"]
        and sha(N / "blind.py") == lock["script"]
    )
    assert read(OUT / "primary.json")["prediction_record"] == sha(N / "signed.json")
    assert lock["utc"] >= m["collected"] > read(N / "probe-lock.json")["created"]
    blocks = rows(N / "blocks.csv")
    assert len(blocks) == len({b["block"] for b in blocks}) == 32
    assert all(
        int(b["size"]) == 50
        and float(b["fit_seconds"]) > 0
        and re.fullmatch(r"[a-f0-9]{64}", b["sha256"])
        for b in blocks
    )
    assert all(
        read(N / "probe-lock.json")["created"] < b["start"] <= b["end"] < m["collected"]
        for b in blocks
    )
    assert Counter(b["block"].split("-")[1] for b in blocks) == {a: 8 for a in ARMS}
    groups = tasks["groups"]
    assert len(groups) == 200
    for d in ["food", "hasy"]:
        h = [s for s in groups if s["task"].startswith(d)]
        assert len(h) == len(set(s["category"] for s in h)) == 100
        assert min(s["available"] for s in h) >= 424
        assert Counter(s["task"] for s in h) == {
            d + str(i).zfill(2): 10 for i in range(10)
        }
    print("Pre-training plan and pre-scoring prediction records match.", flush=True)


def n2():
    registration()
    lock = read(N / "signed.json")
    p = load(N / "predictions.npz")
    key = load(N / "key.npz")
    assert {k: digest(v) for k, v in p.items()} == lock["arrays"]
    assert len(p) == 22
    for v in p.values():
        assert v.shape == (1600, 4) and np.isfinite(v).all() and np.min(v) >= 0
        np.testing.assert_allclose(v.sum(1), 1, atol=1.0e-5)
    classes = np.array(CLASSES)
    records = rows(OUT / "cases.csv")
    assert sorted(int(r["row"]) for r in records) == list(range(1600))
    pairs = defaultdict(list)
    for r in records:
        j = int(r["row"])
        assert (
            key["a"][j] == CLASSES.index(r["activation"]) and key["arm"][j] == r["arm"]
        )
        assert key["q"][j] == r["q"] and r["task"] == r["q"].split("-")[0]
        assert (
            int(r["valid_correct"]) == key["hits"][j]
            and int(r["valid_dominant"]) == key["dominant"][j]
        )
        for k in ("initial", "order", "final"):
            assert r[k] == key[k][j].decode()
        for k, v in p.items():
            col = {"end": "reader", "start": "start_pred"}.get(k, k)
            assert r[col] == classes[v[j].argmax()]
        pairs[r["q"]].append(r)
    assert len(pairs) == 100
    for k in ("initial", "order"):
        assert len(set(r[k] for r in records)) == 100
    for group in pairs.values():
        assert len(group) == len({(r["arm"], r["activation"]) for r in group}) == 16
        for k in ("initial", "order", "start_pred"):
            assert len({r[k] for r in group}) == 1
    # Independent treatment of the case-level forecasts. No feature vectors or generation code.
    data = {}
    for arm in ARMS:
        tab = [u for u in records if u["arm"] == arm]
        assert len(tab) == 400 and Counter(
            u["activation"] for u in tab
        ) == dict.fromkeys(CLASSES, 100)
        true = np.array([r["activation"] for r in tab])
        source = np.array([r["task"][:-2] for r in tab])
        methods = {
            k: np.array(
                [[r[f"{k}-{s}"] == r["activation"] for s in SEEDS] for r in tab], float
            )
            * 100
            for k in ARMS
        }
        metrics = {
            "image": np.array([int(r["valid_correct"]) / 4 for r in tab]),
            "frozen": np.array([r["reader"] == r["activation"] for r in tab]) * 100.0,
            "matched": methods[arm].mean(1),
            "plainFit": methods["plain"].mean(1),
        }
        data[arm] = dict()
        for r in rows(OUT / "tasks.csv"):
            if r["arm"] != arm:
                continue
            take = np.array([u["task"] == r["task"] for u in tab])
            assert take.sum() == int(r["n"]) == 20
            means = {k: float(v[take].mean()) for k, v in metrics.items()}
            data[arm][r["task"]] = means
            for k, m in means.items():
                close(m, r[k])
        for name in ("summary", "recall"):
            for r in rows(OUT / (name + ".csv")):
                if r["arm"] != arm:
                    continue
                take = (
                    np.ones(len(tab), bool)
                    if r["source"] == "all"
                    else source == r["source"]
                )
                if name == "recall":
                    take &= true == r["activation"]
                assert int(r["n"]) == take.sum()
                assert int(r["hits"]) == sum(metrics["frozen"][take] > 0)
                assert int(r["constant"]) == sum(
                    (np.array([int(u["valid_dominant"]) for u in tab]) == 400) & take
                )
                for k, v in metrics.items():
                    close(v[take].mean(), r[k])
                if name == "recall":
                    assert int(r["diagnostic_hits"]) == (methods[arm][take] > 0).sum()
                else:
                    assert (
                        int(r["init"])
                        == sum(
                            (np.array([u["start_pred"] for u in tab]) == true) & take
                        )
                        == take.sum() / 4
                    )
                    assert int(r["at_or_below_chance"]) == sum(
                        metrics["image"][take] <= 10
                    )
                    close(r["sd"], methods[arm][take].mean(0).std(ddof=1))
        for r in rows(OUT / "transfer.csv"):
            if r["test"] != arm:
                continue
            scores = methods[r["fit"]].mean(0)
            for s, v in zip(SEEDS, scores, strict=True):
                close(r["seed" + str(s)], v)
            close(r["mean"], scores.mean())
            close(r["sd"], scores.std(ddof=1))
    tasks = sorted(data["plain"])
    assert len(tasks) == 20 and all(sorted(v) == tasks for v in data.values())
    rng = np.random.default_rng(61603)
    # Reconstruct bootstrap multiplicities rather than reusing means from analyze.py.
    samples = np.column_stack(
        [rng.integers(0, 10, (50000, 10)), 10 + rng.integers(0, 10, (50000, 10))]
    )
    m = read(OUT / "primary.json")
    assert digest(samples) == m["task_index"]
    freq = np.stack([(samples == i).sum(1) for i in range(20)], axis=1)
    rows_c = rows(OUT / "contrasts.csv")
    assert len(rows_c) == 17
    for i, r in enumerate(rows_c):
        k, l, h = r["metric"], r["left"], r["right"]

        def series(a, b):
            return np.array([data[a][t][b] for t in tasks])

        v = series(k, l) - series(k, h) if k in data else series(l, k) - series(h, k)
        lo, hi = np.quantile((freq @ v) / 20, [0.025, 0.975])
        for field, value in zip(
            ["delta", "lo", "hi", "food", "hasy"],
            [v.mean(), lo, hi, v[:10].mean(), v[10:].mean()],
            strict=True,
        ):
            close(r[field], value)
            if i == 0:
                close(m["primary"][field], value)
        if i == 0:
            assert (k, l, h) == ("frozen", "plain", "full")
            assert (v > 0).all() and m["status"] == "decline"
            print(
                f"N2: {v.mean():.2f} points [{lo:.2f}, {hi:.2f}], decline on {sum(v > 0)}/20 tasks.",
                flush=True,
            )
    print(
        "Verified 1,600 paired rows, 22 score arrays, all class, source, fit and interval records.",
        flush=True,
    )


def lineage():
    a = BASE / "lineage"
    c = read(a / "expected/counts.json")
    assert c == read(C / "inputs/counts.json")
    assert sha(C / "inputs/links.npz") == read(C / "locks/lineage.json")["links"]
    idx = load(C / "inputs/links.npz")
    previous = set()
    families = {}
    start = total = n = 0
    trajectories = set()
    counts = Counter()
    splits = defaultdict(set)
    y = []
    for k in [
        "cifar-large",
        "cifar-small",
        "usps",
        "mnist",
        "stl-small",
        "stl-large",
        "fashion",
    ]:
        exp = c["sources"][k]
        roles = Counter()
        labels = Counter()
        with gzip.open(a / "census" / (k + ".csv.gz"), "rt", newline="") as f:
            for r in csv.DictReader(f):
                assert r["source"] == k
                role = r["role"]
                total += 1
                roles[role] += 1
                if role in ("old_test", "old_dev", "fit"):
                    splits[(k, r["group"])].add(role)
                if role != "fit":
                    assert r["fit_index"] == ""
                    continue
                assert n == int(r["fit_index"]) and int(r["epoch"]) > 0
                assert r["flat_sha"] not in previous
                previous.add(r["flat_sha"])
                trajectories.add(r["trajectory"])
                labels[r["activation"]] += 1
                y.append(CLASSES.index(r["activation"]))
                assert idx["group"][n] == families.setdefault(
                    (k, r["group"]), len(families)
                )
                assert (
                    idx["source"][n] == k
                    and idx["trajectory"][n].decode() == r["trajectory"]
                )
                assert idx["hashes"][n].decode() == r["flat_sha"]
                assert list(idx["metadata"][n]) == [
                    r[t]
                    for t in ("epoch", "init", "dropout", "optimizer", "lr", "decay")
                ]
                n += 1
        assert roles == exp["status"] and [labels[t] for t in CLASSES] == exp["classes"]
        assert n - start == roles["fit"]
        start = n
        counts.update(roles)
    assert not any(len(v) > 1 for v in splits.values())
    assert total == c["slots"] == 399386 and n == c["records"] == 121240
    assert (
        len(trajectories) == c["trajectories"] == 13864
        and len(families) == c["linked"] == 13740
    )
    assert digest(np.asarray(y, dtype="i8")) == c["Y"]
    print(
        "Census: 399,386 slots, 121,240 fitted snapshots, 13,864 trajectories, 13,740 groups. No linked train/development/test overlap.",
        flush=True,
    )


def main():
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lineage",
        action="store_true",
        help="Also stream the entire reconstructed checkpoint census",
    )
    ap.add_argument(
        "--manifest", action="store_true", help="Verify the published file digests"
    )
    args = ap.parse_args()
    if args.manifest:
        manifests()
    for script in ("recheck.py", "decision_audit.py"):
        subprocess.run([sys.executable, "-I", "-B", script], cwd=C, check=True)
    n2()
    if args.lineage:
        lineage()
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
