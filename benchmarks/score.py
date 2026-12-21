"""Recount the published activation predictions using only the Python standard library."""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("gelu", "relu", "sigmoid", "tanh")
METHODS = ("genome", "prototype", "theta", "astra", "opus")


def read_panel(name):
    transfer = name == "cifar100"
    with (ROOT / f"{name}.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 200 or Counter(r["truth"] for r in rows) != dict.fromkeys(
        LABELS, 50
    ):
        raise ValueError(f"{name} must have 50 classifiers per activation")
    for i, row in enumerate(rows, 1):
        if row["case"] != str(i):
            raise ValueError(f"{name} case {i} is out of order")
        for method in METHODS:
            limit = {"astra": 80, "opus": 40}.get(method, 200)
            if transfer and method in ("astra", "opus"):
                continue
            valid = LABELS if i <= limit else ("",)
            if row[method] not in valid:
                raise ValueError(f"{name} case {i} has an unexpected {method} answer")
    if transfer:
        groups = Counter((r["task"], r["truth"]) for r in rows)
        if groups != {(str(t), label): 5 for t in range(1, 11) for label in LABELS}:
            raise ValueError("Expected five classifiers per activation on every task")
    return rows


def hits(rows, method="genome"):
    return sum(r[method] == r["truth"] for r in rows)


def report(name, rows, sizes):
    print(f"\n{name:15}", *(f"{m:>10}" for m in METHODS))
    for size in sizes:
        subset = rows[:size]
        counts = [
            str(hits(subset, m)) if all(r.get(m) for r in subset) else "-"
            for m in METHODS
        ]
        print(f"{size:>3} classifiers", *(f"{c:>10}" for c in counts))
    print("\nActual / predicted", *(f"{label:>8}" for label in LABELS))
    for label in LABELS:
        counts = Counter(r["genome"] for r in rows if r["truth"] == label)
        print(f"{label:18}", *(f"{counts[p]:8}" for p in LABELS))


def main():
    report("CIFAR-10", read_panel("cifar10"), (40, 80, 200))
    rows = read_panel("cifar100")
    report("CIFAR-100", rows, (200,))
    print("\nTask (20 each)      genome  prototype      theta")
    for task in range(1, 11):
        group = [r for r in rows if r["task"] == str(task)]
        print(f"{task:14}", *(f"{hits(group, m):10}" for m in METHODS[:3]))
    for m in ("prototype", "theta"):
        wins = sum(r["genome"] == r["truth"] != r[m] for r in rows)
        losses = sum(r["genome"] != r["truth"] == r[m] for r in rows)
        print(
            f"Only genome correct: {wins}. Only {m} correct: {losses}. "
            f"Gap: {100 * (wins - losses) / len(rows):+.1f} points."
        )


if __name__ == "__main__":
    main()
