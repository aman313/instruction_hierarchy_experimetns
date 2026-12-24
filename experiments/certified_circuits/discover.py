"""Paired edge discovery and exact Monte Carlo membership tests."""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from baseline import batches, cases, load
from graph import Graph

FRACTIONS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
START = time.time()


def note(*msg):
    print("result", round(time.time() - START, 2), *msg, flush=True)


def save(out):
    Path("log.tmp").write_text(json.dumps(out, allow_nan=False))
    Path("log.tmp").replace("log.json")


class LoRA(nn.Module):
    # Keep the rank-32 adapter as a separate branch. alpha/r=1 at step 440.
    def __init__(self, base, A, B):
        super().__init__()
        self.weight = base.weight
        self.adapter = (A.to(self.weight), B.to(self.weight))
        assert A.shape == (32, self.weight.shape[1]) and B.shape == (
            self.weight.shape[0],
            32,
        )

    def forward(self, x):
        A, B = self.adapter
        return F.linear(x, self.weight) + F.linear(F.linear(x, A), B)


def adapt(m):
    from safetensors.torch import load_file

    p = Path("adapter_model.safetensors")
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "563b1986c2e65cbe0849a722af99c4c26cc2669f901358d0a09eed4b4ce7e483"
    )
    sd = load_file(p)
    assert len(sd) == 506
    for key in list(sd):
        if not key.endswith(".lora_A.weight"):
            continue
        name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        layer = m.get_submodule(name)
        m.set_submodule(
            name, LoRA(layer, sd.pop(key), sd.pop(key.replace("lora_A", "lora_B")))
        )
    assert not sd
    m.eval()


def certify(scores, draws=1000, p=0.95, tau=0.9):
    n, e = scores.shape
    levels = [round(x * e) for x in FRACTIONS]
    counts = torch.zeros((len(levels), e), dtype=torch.int32, device=scores.device)
    gen = torch.Generator(device=scores.device).manual_seed(7301)
    full = scores.mean(0).abs().argsort(descending=True, stable=True)
    # One shared mask per draw across all edges, levels and directions.
    masks = torch.rand(draws, n, generator=gen, device=scores.device) >= p
    for i in range(0, draws, 16):
        keep = masks[i : i + 16]
        sel = (keep.float() @ scores).abs().argsort(dim=1, descending=True, stable=True)
        for j, width in enumerate(levels):
            idx = sel[:, :width].flatten()
            counts[j].scatter_add_(
                0, idx, keep.any(1)[:, None].expand(-1, width).flatten().int()
            )
    # Exact one-sided test at tau. The CP lower bound exceeds tau iff
    # Pr[Binomial(draws,tau) >= votes] is smaller than the test level.
    alpha = 0.001 / (2 * e * len(levels))
    prob = 0.0
    for k in range(draws, -1, -1):
        prob += math.exp(
            math.lgamma(draws + 1)
            - math.lgamma(k + 1)
            - math.lgamma(draws - k + 1)
            + k * math.log(tau)
            + (draws - k) * math.log1p(-tau)
        )
        if prob >= alpha:
            break
    cutoff = k + 1
    table = []
    for j, width in enumerate(levels):
        inc = int((counts[j] >= cutoff).sum())
        exc = int((counts[j] <= draws - cutoff).sum())
        assert int(counts[j].sum()) == width * int(masks.any(1).sum())
        table.append(
            {"raw": width, "inside": inc, "outside": exc, "abstain": e - inc - exc}
        )
    return (
        full,
        counts,
        {
            "cutoff": cutoff,
            "radius": math.floor(math.log(1.5 - tau) / math.log(p)),
            "empty": int((~masks.any(1)).sum()),
            "table": table,
        },
    )


def match(g, mask, seed):
    # Stratify by receiver layer, projection type and source type
    gen = torch.Generator(device=mask.device).manual_seed(seed)
    out = mask.clone()
    for layer, typ, start, rows, n in g.groups:
        z = out[start : start + rows * n].view(rows, n)
        parts = z.split([g.h, g.k, g.k], dim=0) if typ == "attn" else [z]
        for part in parts:
            src = torch.arange(n, device=mask.device)
            for pick in (
                (src > 0) & (src % (g.h + 1) > 0),
                (src > 0) & (src % (g.h + 1) == 0),
                src == 0,
            ):
                if pick.sum() == 0:
                    continue
                v = part[:, pick].reshape(-1)
                part[:, pick] = v[
                    torch.randperm(len(v), generator=gen, device=mask.device)
                ].view(len(part), -1)
    assert out.bool().sum() == mask.bool().sum()
    return out


def pack(name, g, ranking, counts, details):
    import numpy as np

    np.savez_compressed(
        name + "_masks.zip.npz",
        order=ranking.cpu().numpy().astype("int32"),
        votes=counts.cpu().numpy().astype("uint16"),
        cutoff=details["cutoff"],
    )
    Path(name + "_masks.zip.npz").replace(name + "_masks.zip")
    note("saved masks", name)


def discover(g, data, log, name):
    rows = data["discovery"]
    probe = next(batches(rows[:2], 2))
    ids, y = probe
    _x, z, _ = g.pairs(ids)
    native = g.m(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    diff = (native - z).abs()
    assert (native.argmax(-1) == z.argmax(-1)).all() and diff.max() < 1.0
    log["native_max_error"] = float(diff.max())
    log["edges"] = g.edges
    note("native", log["native_max_error"], "edges", g.edges)
    scores = []
    for j, (ids, y) in enumerate(batches(rows, 2)):
        scores.append(g.attribute(ids, y))
        if j % 10 == 0:
            note(
                name,
                "discovery",
                j * 2 + 2,
                "peak GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )
    scores = torch.cat(scores)
    log["ranked"] = [int(i) for i in scores.mean(0).abs().topk(10).indices]
    note("C2 complete", name, log["ranked"][:3])
    save(log)
    rank, counts, details = certify(scores)
    log["certification"] = details
    pack(name, g, rank, counts, details)
    note("C3 complete", name, [j["inside"] for j in details["table"]])
    save(log)
    return rank, counts, details


if __name__ == "__main__":
    m = load(sys.argv[1])
    data = cases()
    name = sys.argv[2]
    if name == "adapter":
        adapt(m)
    log = {}
    discover(Graph(m), data, log, name)
