"""Audit and summarize C8 using only NumPy and the saved outputs."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

DRAWS = np.random.default_rng(7301).integers(0, 100, (10000, 100))


def correct(rows):
    x = np.asarray(rows)
    assert x.shape == (100, 2, 4) and np.isfinite(x).all()
    return x[:, :, 0] == x[:, :, 2]


def outcomes(rows):
    right = correct(rows)
    return {"correct": int(right.sum()), "both": int(right.all(1).sum())}


def sign_flip(diff):
    """Exact two-sided paired swap test on integer differences in pair scores."""
    observed = abs(int(sum(diff)))
    counts = {0: 1}
    for d in diff:
        if d == 0:
            continue
        updated = {}
        for x, n in counts.items():
            for y in (x - int(d), x + int(d)):
                updated[y] = updated.get(y, 0) + n
        counts = updated
    return sum(n for x, n in counts.items() if abs(x) >= observed) / sum(
        counts.values()
    )


def holm(rows):
    """Exploratory adjustment over every tested certified versus matched contrast."""
    tests = sorted([r for r in rows if r["p_swap"] != ""], key=lambda r: r["p_swap"])
    running = 0
    for j, row in enumerate(tests):
        running = max(running, min(1.0, (len(tests) - j) * row["p_swap"]))
        row["p_holm"] = running


def compare(a, b):
    diff = 50 * (correct(a).sum(1) - correct(b).sum(1))
    interval = np.percentile(diff[DRAWS].mean(1), [2.5, 97.5])
    return {
        "pp": float(diff.mean()),
        "p_swap": sign_flip(diff),
        "lo": round(float(interval[0]), 2),
        "hi": round(float(interval[1]), 2),
    }


def verify(log, path):
    e = log["edges"]
    assert e == 1022815 and len(log["grid"]) == 150
    assert log["cutoffs"] == {"85": 922, "90": 959, "95": 990}
    with np.load(path / "votes8.npz") as a:
        assert np.array_equal(np.sort(a["order"]), np.arange(e))
        for d in ("85", "95", "99"):
            votes = a["votes" + d]
            assert votes.shape == (15, e) and (votes[1:] >= votes[:-1]).all()
            for t, c in log["cutoffs"].items():
                for i, v in enumerate(votes):
                    row = log["grid"][f"d{d}t{t}_{i:02}"]
                    assert v.sum() == row["initial"] * (1000 - log["empty"][d])
                    assert int((v >= c).sum()) == row["size"]
                    assert int((v <= 1000 - c).sum()) == row["excluded"]
    for split in ("validation", "test"):
        labels = np.asarray(log[split]["full"])[:, :, 2:]
        assert np.array_equal(labels[:, 0], labels[:, 1, ::-1])
        assert all(
            np.array_equal(labels, np.asarray(a)[:, :, 2:]) for a in log[split].values()
        )
    for k, v in log["matches"].items():
        n = log["grid"][k]["size"]
        if v.startswith("matched_"):
            assert int(v.split("_")[1]) == n
        elif v in ("full", "counterpart"):
            assert n == (e if v == "full" else 0)
        else:
            assert v.startswith("ordinary") and log["grid"][v]["size"] == n


def report(path, rows):
    log = json.loads((path / "log.json").read_text())
    verify(log, path)
    tab = log["grid"]
    val, test = log["validation"], log["test"]
    result = {
        k: log[k]
        for k in (
            "model",
            "edges",
            "cutoffs",
            "empty",
            "radii",
            "order_changes",
            "vote_changes",
        )
        if k in log
    }
    result.update(
        full=outcomes(test["full"]),
        validation_full=outcomes(val["full"]),
        counterpart=outcomes(test["counterpart"]),
    )
    scores = {k: outcomes(val[v["identity"]])["correct"] for k, v in tab.items()}
    for k, r in tab.items():
        a = r["identity"]
        selected = k in log["matches"] or r["curve"] == "ordinary"
        m = log["matches"].get(k)
        delta = compare(test[a], test[m]) if m else {}
        rows.append(
            {
                "model": log["model"],
                "key": k,
                "curve": r["curve"],
                "initial_fraction": r["fraction"],
                "initial_edges": r["initial"],
                "edges": r["size"],
                "excluded": r.get("excluded", ""),
                "val_correct": scores[k],
                "val_both": outcomes(val[a])["both"],
                "test_correct": outcomes(test[a])["correct"] if selected else "",
                "test_both": outcomes(test[a])["both"] if selected else "",
                "matched_correct": outcomes(test[m])["correct"] if m else "",
                "delta_pp": delta.get("pp", ""),
                "lo_pp": delta.get("lo", ""),
                "hi_pp": delta.get("hi", ""),
                "p_swap": delta.get("p_swap", ""),
                "p_holm": "",
            }
        )
    for kind, chosen in log["selection"].items():
        keys = [k for k in tab if k.startswith("ordinary") == (kind == "ordinary")]
        peak = min(keys, key=lambda k: (-scores[k], tab[k]["size"], k))
        assert peak == chosen["peak"] and tab[peak]["curve"] == chosen["curve"]

        def point(k):
            x = test[tab[k]["identity"]]
            p = {"key": k, "edges": tab[k]["size"], "val": scores[k], **outcomes(x)}
            if k in log["matches"]:
                y = test[log["matches"][k]]
                p.update(matched=outcomes(y), versus_matched=compare(x, y))
            return p

        pick = result[kind] = {"peak": point(peak), "targets": {}}
        for g, k in chosen["targets"].items():
            threshold = int(g) * result["validation_full"]["correct"]
            eligible = [i for i in keys if 100 * scores[i] >= threshold]
            assert k == min(eligible, key=lambda i: (tab[i]["size"], -scores[i], i))
            pt = point(k)
            pt["met_on_test"] = (
                pt["correct"] * 100 >= int(g) * result["full"]["correct"]
            )
            pick["targets"][g] = pt

    def chosen_test(kind):
        return test[tab[result[kind]["peak"]["key"]]["identity"]]

    result["peak_certified_minus_ordinary"] = compare(
        chosen_test("certified"), chosen_test("ordinary")
    )
    return result


def main(out, *paths):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    results = [report(Path(path), rows) for path in paths]
    holm(rows)
    with (out / "grid.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
