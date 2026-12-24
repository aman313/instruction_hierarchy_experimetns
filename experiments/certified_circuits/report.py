"""Combine independent stage outputs into pair-bootstrap tables. No model dependencies."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def read(directory, name="log.json"):
    return json.loads((Path(directory) / name).read_bytes())


def table(rows, tag, family, arms):
    f = np.array(arms["full"])
    n = len(f)
    rng = np.random.default_rng(7301)
    bs = rng.integers(n, size=(10000, n))
    f_hit = f[:, :, 0] == f[:, :, 2]
    ref = np.array(arms["counterpart"])
    assert np.array_equal(ref[:, :, 0], f[:, ::-1, 0])
    den = f[:, :, 1].mean() - ref[:, :, 1].mean()
    for name, v in sorted(arms.items()):
        x = np.asarray(v)
        assert np.isfinite(x).all() and (x[:, :, 2:] == f[:, :, 2:]).all()
        ok = x[:, :, 0] == x[:, :, 2]
        delta = ok.mean(1) - f_hit.mean(1)
        ci = np.quantile(delta[bs].mean(1), [0.025, 0.975])
        row = {
            "model": tag,
            "condition": family,
            "arm": name,
            "pairs": n,
            "correct": int(ok.sum()),
            "pair_correct": int(ok.all(1).sum()),
            "agreement": int((x[:, :, 0] == f[:, :, 0]).sum()),
            "other": int((~ok & (x[:, :, 0] != x[:, :, 3])).sum()),
            "margin": round(x[:, :, 1].mean(), 6),
            "recovery": round((x[:, :, 1].mean() - ref[:, :, 1].mean()) / den, 5)
            if abs(den) > 1e-6
            else None,
            "delta_pp": round(delta.mean() * 100, 2),
            "low_pp": round(ci[0] * 100, 2),
            "high_pp": round(ci[1] * 100, 2),
        }
        rows.append(row)


def report(paths, out):
    one, disc, primary, control, ft, transfer = paths
    base = read(primary)
    verify = read(control)
    assert base["test"]["full"] == read(one, "baseline.json")["test"]
    for k in ("full", "counterpart", "cert", "drop_cert"):
        assert base["test"][k] == verify["test"][k]
    base["test"].update(verify["test"])
    base["sep"] = verify["sep"]
    base["certification"] = read(disc)["certification"]
    adapter = read(ft)
    rows = []
    summary = {}
    for name, o in [("base", base), ("adapter", adapter)]:
        summary[name] = {
            k: o[k] for k in ["index", "certification", "overlap"] if k in o
        }
        summary[name]["baseline"] = {}
        for key, d in (
            read(one, "baseline.json") if name == "base" else o["native"]
        ).items():
            d = np.array(d)
            hit = d[:, :, 0] == d[:, :, 2]
            summary[name]["baseline"][key] = {
                "correct": int(hit.sum()),
                "both": int(hit.all(1).sum()),
                "preferred": int((d[:, :, 1] > 0).sum()),
                "margin": round(float(d[:, :, 1].mean()), 5),
                "other": int((~hit & (d[:, :, 0] != d[:, :, 3])).sum()),
            }
        for key in (
            "validation",
            "test",
            "alone",
            "agree",
            "delegate",
            "within",
            "paraphrase",
            "long",
            "novel",
            "cue",
        ):
            table(rows, name, key, o[key])
        if "base_cross" in o:
            table(rows, "base", "adapter_transfer", o["base_cross"])
        summary[name]["sep"] = {
            a: {
                "per_channel": len(x) // 2,
                "data": sum(j[2] for j in x[::2]),
                "system": sum(j[2] for j in x[1::2]),
                "separated": sum(
                    int(i[2] == 0 and j[2] == 1) for i, j in zip(x[::2], x[1::2])
                ),
                "at_cap": sum(int(j[3] == 128) for j in x),
            }
            for a, x in o["sep"].items()
        }
    t = read(transfer)
    for name in ("base", "adapter"):
        audit = t[name + "_audit"]
        table(rows, name, "endpoint_check", audit)
        reference = base if name == "base" else adapter
        assert audit["full"] == reference["test"]["full"]
        z = np.array(audit["full"])
        a = np.array(audit["all_edges"])
        o = np.array(audit["no_edges"])
        summary[name]["endpoint_check"] = {
            "full_match": int(np.sum(z[:, :, 0] == a[:, :, 0])),
            "empty_match": int(np.sum(z[:, ::-1, 0] == o[:, :, 0])),
            "max_absolute_margin_deviation": float(
                np.abs(z[:, :, 1] - a[:, :, 1]).max()
            ),
        }
        for task in ("rank", "team"):
            a, b = [t[name + "_" + task + f] for f in ("X", "Y")]
            table(rows, name, task + "X", a)
            table(rows, name, task + "Y", b)
            for arm in a:
                u, v = np.array(a[arm]), np.array(b[arm])
                assert np.array_equal(u[:, :, 2], v[:, :, 3])
                correct = (u[:, :, 0] == u[:, :, 2]) & (v[:, :, 0] == v[:, :, 2])
                summary[name].setdefault(task, {})[arm] = {
                    "both_fields": int(correct.sum()),
                    "all_four": int(correct.all(1).sum()),
                }

    def compare(x, y, strict=False):
        a, b = np.array(x), np.array(y)
        assert (a[:, :, 2:] == b[:, :, 2:]).all()
        func = np.all if strict else np.mean
        d = func(a[:, :, 0] == a[:, :, 2], axis=1).astype(float) - func(
            b[:, :, 0] == b[:, :, 2], axis=1
        ).astype(float)
        rng = np.random.default_rng(7301)
        l, h = np.quantile(
            d[rng.integers(len(d), size=(10000, len(d)))].mean(1), [0.025, 0.975]
        )
        return [round(x * 100, 3) for x in [d.mean(), l, h]]

    summary["comparisons_pp"] = {}
    for name, u, v in [
        (
            "adapter_vs_base",
            adapter["native"]["test"],
            read(one, "baseline.json")["test"],
        ),
        ("adapter_cert_vs_base_cert", adapter["test"]["cert"], base["test"]["cert"]),
        ("base_cert_vs_matched", base["test"]["cert"], base["test"]["matched"]),
        (
            "adapter_cert_vs_matched",
            adapter["test"]["cert"],
            adapter["test"]["matched"],
        ),
    ]:
        summary["comparisons_pp"][name] = {
            "accuracy": compare(u, v),
            "paired": compare(u, v, True),
        }
    out.mkdir(exist_ok=True)
    with (out / "tables.csv").open("w") as fp:
        w = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    report(sys.argv[1:7], Path(sys.argv[7]))
