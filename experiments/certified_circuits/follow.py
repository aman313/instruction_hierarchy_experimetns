"""Exact edge count control plus exploratory comparison to less stratified randomization."""

import sys

import torch

from baseline import cases, load
from discover import adapt, note, save
from evaluate import read_masks, run, stats
from graph import Graph


def main():
    m = load(sys.argv[1])
    g = Graph(m)
    phase = sys.argv[2]
    log = {}
    data = cases()
    rank, hits, d = read_masks("base", m.device)
    idx = int(sys.argv[3])
    chosen = (hits[idx] >= d["cutoff"]).to(m.dtype)
    n = int(chosen.bool().sum())
    if phase == "controls":
        from natural import evaluate_sep

        matched = torch.zeros_like(chosen)
        matched[rank[:n]] = 1
        opts = {"matched": matched, "cert": chosen}
        gen = torch.Generator(device=m.device).manual_seed(789)
        for j in range(3):
            r = chosen[torch.randperm(len(chosen), generator=gen, device=m.device)]
            opts["uniform" + str(j)] = r
        assert all(int(a.bool().sum()) == n for a in opts.values())
        opts.update({"drop_" + k: 1 - v for k, v in opts.items()})
        log["test"] = run(g, data["test"], opts)
        note(
            "integer count", n, [(k, v["exact"]) for k, v in stats(log["test"]).items()]
        )
        save(log)
        log["sep"] = evaluate_sep(g, chosen)
        save(log)
    elif phase == "transfer":
        for name in ("base", "adapter"):
            if name == "adapter":
                adapt(m)
                _, hits, d = read_masks(name, m.device)
                chosen = (hits[int(sys.argv[4])] >= d["cutoff"]).to(m.dtype)
            # Exploratory endpoint audit and two controls for the
            # embedding -> first MLP edge fixed by source-stratified matching.
            all_edges = torch.ones_like(chosen)
            single = torch.zeros_like(chosen)
            single[48] = 1
            assert g.groups[1][2] == 48
            no_embedding = chosen.clone()
            for _, _, start, r, n in g.groups:
                no_embedding[start : start + r * n : n] = 0
            audit = run(
                g,
                data["test"],
                {
                    "all_edges": all_edges,
                    "no_edges": 1 - all_edges,
                    "drop_first_mlp_input": 1 - single,
                    "drop_nonembedding": 1 - no_embedding,
                    "drop_embedding_only": 1 - (chosen - no_embedding),
                },
            )
            log[name + "_audit"] = audit
            note("audit", name, [(a, v["exact"]) for a, v in stats(audit).items()])
            save(log)
            for k in ("rankX", "rankY", "teamX", "teamY"):
                out = run(g, data[k], {"cert": chosen, "drop": 1 - chosen})
                log[name + "_" + k] = out
                note("C7", name, k, [(a, v["exact"]) for a, v in stats(out).items()])
                save(log)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main()
