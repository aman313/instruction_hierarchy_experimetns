"""Decode the selected Qwen3 edge indices and inspect their connectivity."""

import csv
import sys

import numpy as np


def groups():
    sources = ["embedding"]
    for i in range(36):
        heads = [f"L{i}H{h}" for h in range(32)]
        for k, count in [("Q", 32), ("K", 8), ("V", 8)]:
            for h in range(count):
                yield (
                    sources,
                    f"L{i}{k}{h}",
                    [heads[h]] if k == "Q" else heads[4 * h : 4 * h + 4],
                )
        sources.extend(heads)
        yield sources, f"L{i}MLP.in", [f"L{i}MLP"]
        sources.append(f"L{i}MLP")
    yield sources, "readout", ["output"]


def decode(votes, order, cutoff):
    ranks = np.argsort(order)
    n = 0
    for sources, dest, writes in groups():
        for j in np.flatnonzero(votes[n : n + len(sources)] >= cutoff):
            yield (
                n + j,
                sources[j],
                dest,
                writes,
                int(votes[n + j]),
                int(ranks[n + j]) + 1,
            )
        n += len(sources)
    assert n == len(votes)


def export(path, index, out):
    with np.load(path) as f:
        rows = list(decode(f["votes"][index], f["order"], int(f["cutoff"])))
    # Reachability counts only architectural paths, independent of values.
    upstream = {"embedding"}
    for _, src, dst, writes, _, _ in rows:
        if src in upstream:
            upstream.update(writes)
    downstream = {"output"}
    for _, src, dst, writes, _, _ in reversed(rows):
        if downstream.intersection(writes):
            downstream.add(src)
    with open(out, "w") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "edge",
                "source",
                "receiver",
                "votes",
                "full_data_rank",
                "on_input_output_path",
            ]
        )
        for edge, src, dst, writes, v, r in rows:
            w.writerow(
                [
                    int(edge),
                    src,
                    dst,
                    v,
                    r,
                    int(src in upstream and bool(downstream.intersection(writes))),
                ]
            )
    print(
        "retained",
        len(rows),
        "on path",
        sum(
            src in upstream and bool(downstream.intersection(writes))
            for _, src, _, writes, _, _ in rows
        ),
    )


if __name__ == "__main__":
    export(sys.argv[1], int(sys.argv[2]), sys.argv[3])
