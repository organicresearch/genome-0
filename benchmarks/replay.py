"""Run Genome-0 on both sets of summaries and verify every published choice."""

import argparse
import statistics
import time

import numpy as np
import torch
from safetensors.numpy import load_file

import genome
from benchmarks.score import ROOT, hits, read_panel


def replay(name, reader):
    inputs = load_file(ROOT / f"{name}.safetensors")
    x = genome.read_records(inputs)
    rows = read_panel(name)
    if len(x) != len(rows):
        raise ValueError(f"{name} has {len(x)} inputs for {len(rows)} cases")
    scores = genome.predict(x, reader)
    truth = np.array([r["truth"] for r in rows])
    choices = {key: np.array(genome.CLASSES)[v.argmax(1)] for key, v in scores.items()}
    wrong = np.flatnonzero(choices["pooled"] != [r["genome"] for r in rows])
    if wrong.size:
        raise ValueError(f"{name} predictions differ on cases {(wrong + 1).tolist()}")
    counts = {key: int((pred == truth).sum()) for key, pred in choices.items()}
    print(
        f"{name}: {len(rows)} predictions match. Correct out of {len(rows)}: {counts}"
    )
    if name == "cifar100":
        # Resample whole tasks. The same draws apply to all three methods.
        draws = np.random.default_rng(202612191641).integers(0, 10, size=(10000, 10))
        for method in ("theta", "prototype"):
            gaps = []
            for task in range(1, 11):
                group = [r for r in rows if r["task"] == str(task)]
                gaps.append(hits(group) - hits(group, method))
            sampled = np.array(gaps)[draws].sum(axis=1) * 100 / len(rows)
            lo, hi = np.percentile(sampled, [2.5, 97.5])
            gap = sum(gaps) * 100 / len(rows)
            print(
                f"Genome-0 minus {method}: {gap:+.1f} points (95% interval {lo:+.1f} to {hi:+.1f})"
            )
    return counts


def timing(reader):
    flat = load_file(ROOT.parent / "examples/cnn3.safetensors")["flat"]
    times = []
    for i in range(105):
        j = i % len(flat)
        case = {"flat": flat[j : j + 1]}
        start = time.perf_counter_ns()
        genome.infer(case, reader=reader)
        if i >= 5:
            times.append((time.perf_counter_ns() - start) / 1e6)
    print(f"100 single CNN3 calls, median {statistics.median(times):.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timing", action="store_true", help="Also time single CNN3 predictions"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = genome.load_reader()
    for panel in ("cifar10", "cifar100"):
        replay(panel, model)
    if args.timing:
        timing(model)
