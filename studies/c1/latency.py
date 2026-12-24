"""Post-hoc deterministic replication of the strongest kernel control and matched timing."""

from pathlib import Path
import time, numpy as np
from kernels import design, SVC
from learn import resources, env, fit_data, norm, sha
from vote import targets
from methods import verified, read_json, write_json
import genome as g


def main():
    resources(1)
    out = Path("analysis/kernel-replay.json")
    if out.exists():
        raise FileExistsError(out)
    x, y = fit_data()
    raw = np.vstack([targets(k) for k in ("development", "evaluation")])
    tr = g.design(x)
    prep = norm(tr)
    a = g.normalized(tr, prep).astype("float64")
    rec = read_json("stats/kernels/121240-236.json")
    saved = verified("stats/kernels/121240-236.npz", rec["sha"])["pred"]
    assert sha(a) == rec["train"] and sha(y) == rec["labels"]
    t = time.perf_counter()
    model = SVC(C=1, gamma=1 / 236, kernel="rbf", cache_size=1536).fit(a, y)
    elapsed = time.perf_counter() - t
    assert np.array_equal(model.n_support_, rec["n_support"])
    reader = g.load_reader()
    expected = np.concatenate(
        [
            verified("stats/release-" + k + ".npz")["pooled"].argmax(1)
            for k in ("development", "evaluation")
        ]
    )

    def kernel():
        return model.predict(g.normalized(g.design(raw), prep).astype("f8"))

    def release():
        return g.predict(raw, reader)["pooled"].argmax(-1)

    def one(f, reference):
        t = time.perf_counter()
        labels = f()
        dt = time.perf_counter() - t
        np.testing.assert_array_equal(labels, reference)
        return dt

    print("second fit", elapsed, flush=True)
    times = dict(svm=[], genome=[])
    for j in range(6):
        order = [("genome", release, expected), ("svm", kernel, saved)]
        for key, f, reference in order if j % 2 == 0 else order[::-1]:
            dt = one(f, reference)
            if j:
                times[key].append(dt)
    write_json(
        out,
        dict(
            environment=env(),
            n=len(raw),
            x_sha=sha(raw),
            train_sha=sha(a),
            matched=len(saved),
            seconds=times,
            fit_seconds=elapsed,
            support=int(model.n_support_.sum()),
            median_s={k: float(np.median(v)) for k, v in times.items()},
        ),
    )
    print(out.read_text()[-170:])


if __name__ == "__main__":
    main()
