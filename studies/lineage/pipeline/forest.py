"""Export fitted sklearn forests as plain, architecture-independent numeric arrays."""

import numpy as np


def export(ensemble):
    tables = []
    roots = []
    offset = 0
    for member in ensemble.estimators_:
        t = member.tree_
        n = t.node_count
        values = t.value.reshape(n, -1)
        if hasattr(ensemble, "classes_"):
            values = values / values.sum(1, keepdims=True).clip(min=1.0e-16)
        child = np.column_stack((t.children_left, t.children_right))
        node = np.arange(n)
        idx = np.where(child < 0, node[:, None], child) + offset
        tables.append(
            {
                "idx": idx.astype("i4"),
                "feat": t.feature.clip(min=0).astype("i4"),
                "cut": t.threshold,
                "prob": values.astype("f4"),
            }
        )
        roots.append(offset)
        offset += n
    return {
        "roots": np.array(roots, dtype="i4"),
        **{k: np.concatenate([t[k] for t in tables]) for k in tables[0]},
    }


