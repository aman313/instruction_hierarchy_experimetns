"""C8 regression checks using small CPU tensors."""

import math

import torch

from c8 import DELETE, DRAWS, LEVELS, TAU, cutoff, select, votes
from discover import FRACTIONS, certify


def test_cutoffs():
    e = 1022815
    denominator = 1000 * 2 * e * len(DELETE) * len(TAU) * len(LEVELS)
    for t in TAU:
        c = cutoff(e, t / 100)

        def tail(start, t=t):
            return (
                sum(
                    math.comb(DRAWS, i) * t**i * (100 - t) ** (DRAWS - i)
                    for i in range(start, DRAWS + 1)
                )
                * denominator
            )

        assert tail(c) < 100**DRAWS <= tail(c - 1)


def test_prefix_and_empty():
    s = torch.randn(100, 1003, generator=torch.Generator().manual_seed(21))
    widths = [round(x * s.shape[1]) for x in LEVELS]
    for d in DELETE:
        counts, empty = votes(s, d / 100, widths)
        assert torch.equal(counts[: len(FRACTIONS)], certify(s, p=d / 100)[1])
        assert (counts[1:] >= counts[:-1]).all()
        assert (counts[-1] == DRAWS - empty).all()
        if d == 99:
            assert int(counts.max()) < cutoff(s.shape[1], 0.85)


def test_select():
    table = {}
    exact = {"full": 151}
    for curve, points in {
        "ordinary": [(20, 135), (40, 136), (100, 151)],
        "d85t85": [(19, 136), (25, 153), (100, 151)],
        "d95t90": [(18, 135), (35, 153), (100, 151)],
    }.items():
        for i, (size, score) in enumerate(points):
            key = f"{curve}_{i:02}"
            table[key] = {"size": size, "identity": key, "curve": curve}
            exact[key] = score
    picks = select(table, exact)
    assert picks["certified"]["peak"] == "d85t85_01"
    assert picks["certified"]["targets"] == {
        "80": "d95t90_00",
        "90": "d85t85_00",
        "95": "d85t85_01",
        "100": "d85t85_01",
    }
    assert picks["ordinary"]["targets"]["90"] == "ordinary_01"


def test_paired_comparisons():
    import itertools

    from c8_report import holm, sign_flip

    for x in ([1, -2, 1, 0, 2], [0, 0], [1, 1, 1, 1], [-1, -1, -1, 2]):
        brute = [
            sum(a * b for a, b in zip(x, sign))
            for sign in itertools.product([-1, 1], repeat=len(x))
        ]
        assert sign_flip(x) == sum(abs(t) >= abs(sum(x)) for t in brute) / len(brute)
    rows = [{"p_swap": p} for p in [0.04, "", 0.01, 0.012, 1]]
    holm(rows)
    assert [r.get("p_holm") for r in rows] == [0.08, None, 0.04, 0.04, 1]
