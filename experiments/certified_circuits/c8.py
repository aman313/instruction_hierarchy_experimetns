"""C8. Full deletion grid on validation, then frozen curves and matched controls."""

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import torch

from baseline import batches, cases, load, summary
from discover import FRACTIONS, adapt, note, save
from evaluate import read_masks, run
from graph import Graph

LEVELS = FRACTIONS + [i / 10 for i in range(3, 11)]
DELETE = (85, 95, 99)
TAU = (85, 90, 95)
GOALS = (80, 90, 95, 100)
DRAWS = 1000


def cutoff(edges, tau):
    alpha = 0.001 / (2 * edges * len(LEVELS) * len(DELETE) * len(TAU))
    tail = 0
    for k in range(DRAWS, -1, -1):
        tail += math.exp(
            math.lgamma(DRAWS + 1)
            - math.lgamma(k + 1)
            - math.lgamma(DRAWS - k + 1)
            + k * math.log(tau)
            + (DRAWS - k) * math.log1p(-tau)
        )
        if tail >= alpha:
            return k + 1
    raise ValueError("No cutoff")


def votes(scores, p, widths):
    n, e = scores.shape
    device = scores.device
    gen = torch.Generator(device=device).manual_seed(7301)
    masks = torch.rand(DRAWS, n, generator=gen, device=device) >= p
    counts = torch.zeros((len(widths), e), dtype=torch.int32, device=device)
    for keep in masks.split(16):
        order = (
            (keep.float() @ scores).abs().argsort(dim=1, descending=True, stable=True)
        )
        valid = keep.any(1)[:, None].int()
        # Count disjoint rank intervals once, then prefix-sum over budgets.
        start = 0
        for c, end in zip(counts, widths):
            idx = order[:, start:end]
            c.scatter_add_(0, idx.flatten(), valid.expand_as(idx).flatten())
            start = end
    counts = counts.cumsum(0, dtype=torch.int32)
    empty = int((~masks.any(1)).sum())
    assert counts.sum(1).tolist() == [k * (DRAWS - empty) for k in widths]
    return counts, empty


def grid(scores, previous, log):
    e = scores.shape[1]
    order = scores.mean(0).abs().argsort(descending=True, stable=True)
    widths = [round(e * frac) for frac in LEVELS]
    thresholds = {t: cutoff(e, t / 100) for t in TAU}
    log.update(edges=e, cutoffs=thresholds, empty={}, radii={}, grid={})
    if previous is not None:
        log["order_changes"] = int((order != previous[0]).sum())
    data = {"order": order.cpu().numpy().astype("int32")}
    masks = {}

    def add(curve, j, mask):
        key = f"{curve}_{j:02}"
        size = int(mask.sum())
        identity = "full" if size == e else "counterpart" if size == 0 else key
        log["grid"][key] = {
            "curve": curve,
            "fraction": LEVELS[j],
            "initial": widths[j],
            "size": size,
            "identity": identity,
        }
        if identity == key:
            masks[key] = mask
        return key

    for j, k in enumerate(widths):
        add("ordinary", j, top(order, k))
    for d in DELETE:
        counts, empty = votes(scores, d / 100, widths)
        log["empty"][d] = empty
        data[f"votes{d}"] = counts.cpu().numpy().astype("uint16")
        if d == 95 and previous is not None:
            log["vote_changes"] = int((counts[: len(FRACTIONS)] != previous[1]).sum())
        for t, cut in thresholds.items():
            curve = f"d{d}t{t}"
            log["radii"][curve] = math.floor(
                math.log(1.5 - t / 100) / math.log(d / 100)
            )
            for j, c in enumerate(counts):
                key = add(curve, j, c >= cut)
                log["grid"][key]["excluded"] = int((c <= DRAWS - cut).sum())
        note("votes", d, "empty", empty, "cutoffs", thresholds)
    np.savez_compressed("votes8.npz", **data)
    return masks, order


def top(order, k):
    x = torch.zeros_like(order, dtype=torch.bool)
    x[order[:k]] = True
    return x


def select(table, exact):
    """Use validation only. Keep the selected hyperparameters fixed along each curve."""

    def choose(keys):
        def size(k):
            return table[k]["size"]

        def score(k):
            return exact[table[k]["identity"]]

        peak = min(keys, key=lambda k: (-score(k), size(k), k))
        targets = {}
        for target in GOALS:
            eligible = [k for k in keys if 100 * score(k) >= target * exact["full"]]
            if eligible:
                targets[str(target)] = min(
                    eligible, key=lambda k: (size(k), -score(k), k)
                )
            else:
                targets[str(target)] = None
        return {"peak": peak, "targets": targets, "curve": table[peak]["curve"]}

    return {
        name: choose(
            [k for k in table if k.startswith("ordinary") == (name == "ordinary")]
        )
        for name in ("ordinary", "certified")
    }


def score(g, rows, masks, log, split):
    out = log[split] = {}
    for j in range(0, len(masks), 18):
        block = {k: masks[k].to(g.m.dtype) for k in list(masks)[j : j + 18]}
        result = run(g, rows, block, verify=(j == 0))
        if j:
            for key in ("full", "counterpart"):
                assert out[key] == result[key]
        out.update(result)
        save(log)
        note(split, len(out) - 2, "of", len(masks))


def main(root, name, cache=None):
    assert name in ("base", "adapter")
    data = cases()
    m = load(root)
    if name == "adapter":
        adapt(m)
    g = Graph(m)
    log = {"model": name}
    values = []
    for j, (ids, y) in enumerate(batches(data["discovery"], 2)):
        values.append(g.attribute(ids, y))
        if j % 10 == 9:
            note(name, "discovery pairs", 2 * (j + 1))
    scores = torch.cat(values)
    assert scores.shape == (100, g.edges) and torch.isfinite(scores).all()
    raw = scores.cpu().numpy()
    log["scores_sha256"] = hashlib.sha256(raw.tobytes()).hexdigest()
    if cache:
        with Path(cache).open("xb") as f:
            np.save(f, raw, allow_pickle=False)
    previous = (
        read_masks(name, m.device) if Path(name + "_masks.zip").is_file() else None
    )
    masks, order = grid(scores, previous, log)
    note(name, "rank/vote changes", log.get("order_changes"), log.get("vote_changes"))
    save(log)
    score(g, data["validation"], masks, log, "validation")
    table = log["grid"]
    chosen = log["selection"] = select(
        table, {k: summary(v)["exact"] for k, v in log["validation"].items()}
    )
    cert = chosen["certified"]
    wanted = {k for k, r in table.items() if r["curve"] in ("ordinary", cert["curve"])}
    wanted.update(k for k in cert["targets"].values() if k)
    planned = {k: v for k, v in masks.items() if k in wanted}
    matches = log["matches"] = {}
    raw_sizes = {
        r["size"]: r["identity"] for r in table.values() if r["curve"] == "ordinary"
    }
    raw_sizes[0] = "counterpart"
    for k in sorted(wanted):
        if table[k]["curve"] == "ordinary":
            continue
        n = table[k]["size"]
        if n not in raw_sizes:
            raw_sizes[n] = f"matched_{n}"
            planned[raw_sizes[n]] = top(order, n)
        matches[k] = raw_sizes[n]
    save(log)
    note("locked", chosen)
    score(g, data["test"], planned, log, "test")
    for x in (chosen["ordinary"], cert):
        key = x["peak"]
        note(
            "test peak selected on validation",
            key,
            table[key]["size"],
            summary(log["test"][table[key]["identity"]]),
        )
    note("complete", name)


if __name__ == "__main__":
    main(*sys.argv[1:])
