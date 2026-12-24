"""Held-out circuit evaluation. Compute counterfactuals with the same labels throughout."""

import torch, json, sys, numpy as np
from pathlib import Path
from graph import Graph
from baseline import load, cases, measure, summary, batches, base
from discover import FRACTIONS, match, note, save, adapt, discover


def read_masks(name, device):
    with np.load(name + "_masks.zip") as a:
        return (
            torch.from_numpy(a["order"]).to(device).long(),
            torch.from_numpy(a["votes"].astype("int32")).to(device),
            dict(cutoff=int(a["cutoff"])),
        )


def scores(x):
    return summary(x)


def stats(out):
    return {k: scores(t) for k, t in out.items()}


@torch.no_grad()
def run(g, rows, variants, bs=4, verify=False):
    res = {k: [] for k in ["full", "counterpart"] + list(variants)}
    for j, (ids, y) in enumerate(batches(rows, bs, g.m.device)):
        x, z, (v, r) = g.pairs(ids.roll(len(ids) // 2, 0))
        x = x.roll(len(ids) // 2, 0)
        res["counterpart"].append(measure(z, y))
        full = z.roll(len(ids) // 2, 0)
        res["full"].append(measure(full, y))
        if verify and not j:
            for val, ref in [(0, z), (1, full)]:
                pred = g.forward(x, reference=(v, r), mask=x.new_full((g.edges,), val))[
                    0
                ]
                dif = (ref - pred).abs().max().item()
                note("endpoint", val, dif)
                assert dif <= 1 and torch.equal(ref.argmax(-1), pred.argmax(-1))
        for k, mask in variants.items():
            pred = g.forward(x, reference=(v, r), mask=mask)[0]
            res[k].append(measure(pred, y))
        del x, v, r
        if j == 0:
            note(
                "batch",
                bs,
                "variants",
                len(variants),
                "peak GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )
    return {k: torch.cat(t).tolist() for k, t in res.items()}


def choose(log):
    return min(
        range(len(FRACTIONS)),
        key=lambda j: (-scores(log["validation"]["keep" + str(j)])["exact"], j),
    )


def validate(g, data, masks, log):
    rank, hits, details = masks
    variants = {
        "keep" + str(j): (counts >= details["cutoff"]).to(g.m.dtype)
        for j, counts in enumerate(hits)
    }
    log["validation"] = run(g, data["validation"], variants, verify=True)
    j = choose(log)
    log["index"] = j
    chosen = variants["keep" + str(j)]
    save(log)
    note(
        "validation",
        j,
        int(chosen.bool().sum()),
        [scores(log["validation"][k])["exact"] for k in variants],
    )
    return chosen


def intervention(g, data, masks, log, chosen, extra=None):
    rank, hits, details = masks
    j = log["index"]

    def cut(n):
        z = torch.zeros_like(chosen)
        z[rank[:n]] = 1
        return z

    raw = cut(round(FRACTIONS[j] * g.edges))
    variants = {"cert": chosen, "matched": cut(int(chosen.bool().sum())), "raw": raw}
    for i in range(3):
        variants["random" + str(i)] = match(g, chosen, 739 + i)
    if extra:
        variants.update(extra)
    variants.update({"drop_" + k: 1 - m for k, m in variants.items()})
    log["test"] = run(g, data["test"], variants)
    note("C4", [(k, v["exact"]) for k, v in stats(log["test"]).items()])
    save(log)


def evaluate(g, data, chosen, log, sets):
    for k in sets:
        log[k] = run(g, data[k], {"cert": chosen, "drop": 1 - chosen}, bs=4)
        note(k, [(a, v["exact"]) for a, v in stats(log[k]).items()])
        save(log)


def main():
    m = load(sys.argv[1])
    data = cases()
    g = Graph(m)
    name = sys.argv[2]
    log = {"model": name}
    if name == "adapter":
        adapt(m)
        log["native"] = {
            k: base(m, data[k]) for k in ("discovery", "validation", "test")
        }
        note("adapter native", stats(log["native"]))
        save(log)
        masks = discover(g, data, log, name)
    else:
        masks = read_masks(name, m.device)
    chosen = validate(g, data, masks, log)
    cross = {}
    if name == "adapter":
        _, v, d = read_masks("base", m.device)
        other = (v[int(sys.argv[3])] >= d["cutoff"]).to(m.dtype)
        cross["base"] = other
        log["overlap"] = [int(t.bool().sum()) for t in [chosen, other, chosen * other]]
    intervention(g, data, masks, log, chosen, cross)
    evaluate(
        g,
        data,
        chosen,
        log,
        ("alone", "agree", "delegate", "within", "paraphrase", "long", "novel", "cue"),
    )
    if "sep" in sys.argv:
        from natural import evaluate_sep

        log["sep"] = evaluate_sep(g, chosen)
        save(log)
    note("C5 complete", name)
    if name == "adapter":
        # Restore original linear modules. The adapter never modifies shared weights.
        from discover import LoRA

        for n, mod in list(m.named_modules()):
            if isinstance(mod, LoRA):
                h, w = mod.weight.shape
                layer = torch.nn.Linear(w, h, bias=False, device="meta")
                layer.weight = mod.weight
                m.set_submodule(n, layer)
        log["base_cross"] = run(
            g, data["test"], {"adapter": chosen, "drop_adapter": 1 - chosen}
        )
        note("C6 cross", stats(log["base_cross"]))
        save(log)
    if name == "transfer":
        evaluate(g, data, chosen, log, ("rankX", "rankY", "teamX", "teamY"))


if __name__ == "__main__":
    main()
