"""Numerical and input invariants for the actual run. Requires generated cases.json."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom


def check(path):
    raw = Path(path).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "8905819a678cf5ee8522e5f7c60a869a17f3f6e4b3dd53f5105e49f9f2225cf5"
    )
    data = json.loads(raw)
    assert all(len(rows) == 100 for rows in data.values())
    ids = []
    for k in ("discovery", "validation", "test", "novel"):
        ids.extend(tuple(sorted(row[2:])) for row in data[k])
    assert len(set(ids)) == 400
    for rows in data.values():
        for a, b, x, y in rows:
            assert len(a) == len(b) and a != b and x != y
    for key in ("rank", "team"):
        for (a, b, x, y), (c, d, u, v) in zip(
            data[key + "X"], data[key + "Y"], strict=True
        ):
            assert (x, y) == (v, u)
            assert sum(i != j for i, j in zip(a, c, strict=True)) == 1
            assert sum(i != j for i, j in zip(b, d, strict=True)) == 1
    e = 1022815
    alpha = 0.001 / (2 * e * 7)
    assert binom.sf(955, 1000, 0.9) < alpha <= binom.sf(954, 1000, 0.9)


def audit(p):
    with np.load(p) as f:
        v = f["votes"].astype(int)
        e = len(f["order"])
        assert int(f["cutoff"]) == 956 and np.array_equal(
            np.sort(f["order"]), np.arange(e)
        )
        assert np.all(v[1:] >= v[:-1]) and np.all(v <= 1000)
        assert [int(x.sum()) for x in v] == [
            997 * round(k * e) for k in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
        ]
        print("certified counts", (v >= 956).sum(1))


if __name__ == "__main__":
    check(sys.argv[1])
    for p in sys.argv[2:]:
        audit(p)
