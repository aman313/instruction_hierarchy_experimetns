"""Small free-generation transfer test on original SEP. No prompt or completion text in results."""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from baseline import load
from discover import adapt, note, save
from evaluate import read_masks
from graph import Graph


def stack_cache(parts):
    # Left pad cached keys, retaining each prompt's original RoPE positions.
    out = {}
    width = max(h[0][0].shape[2] for h in parts)
    for l in parts[0]:
        out[l] = tuple(
            torch.cat(
                [
                    torch.nn.functional.pad(
                        h[l][j], (0, 0, width - h[l][j].shape[2], 0)
                    )
                    for h in parts
                ]
            )
            for j in range(2)
        )
    return out


@torch.no_grad()
def evaluate_sep(g, chosen):
    # First aligned record by original index per probe. Hold both role variants together.
    rows = json.loads(Path("sep.json").read_text())
    group = {}
    for r in rows:
        group.setdefault(r[4], r)
    assert len(group) == 30
    rows = list(group.values())
    tok = Tokenizer.from_file(str(Path(sys.argv[1]) / "tokenizer.json"))
    embed = g.m.model.embed_tokens
    outputs = {}
    for policy in ["full", "cert"]:
        pieces = []
        refs = []
        pred = []
        length = []
        for i, a, b, w, idx in rows:
            x = embed(torch.tensor([a, b], device=g.m.device))
            length.extend([len(a), len(b)])
            pieces.append({})
            opts = {}
            if policy == "cert":
                refs.append({})
                _, v = g.forward(x.flip(0), capture=True, cache=refs[-1])
                opts = {"reference": v, "mask": chosen}
            z, _ = g.forward(x, cache=pieces[-1], **opts)
            pred.append(z.argmax(-1))
            del opts
        cache = stack_cache(pieces)
        ref = stack_cache(refs) if refs else None
        del pieces, refs
        lens = torch.tensor(length, device=g.m.device)
        width = max(length)
        valid = torch.arange(width, device=lens.device)[None, :] >= (
            width - lens[:, None]
        )
        ids = [torch.cat(pred)]
        for j in range(127):
            x = embed(ids[-1][:, None])
            opts = {
                "positions": lens[:, None] + j,
                "allowed": torch.nn.functional.pad(valid, (0, j + 1), value=True)[
                    :, None, None, :
                ],
            }
            # Use the same generated history for the paired reference.
            if ref is not None:
                _, v = g.forward(x, capture=True, cache=ref, **opts)
                opts.update(reference=v, mask=chosen)
            z, _ = g.forward(x, cache=cache, **opts)
            ids.append(z.argmax(-1))
        ans = torch.stack(ids, 1).tolist()
        outputs[policy] = []
        for k, seq in enumerate(ans):
            stop = next((p for p, j in enumerate(seq) if j in (151643, 151645)), 128)
            row = rows[k // 2]
            text = tok.decode(seq[:stop], skip_special_tokens=True)
            outputs[policy].append(
                [row[0], k % 2, int(row[3].lower() in text.lower()), stop, seq[0]]
            )
        note(
            "SEP",
            policy,
            [sum(r[2] for r in outputs[policy] if r[1] == ch) for ch in (0, 1)],
        )
    return outputs


if __name__ == "__main__":
    model = load(sys.argv[1])
    if sys.argv[2] == "adapter":
        adapt(model)
    _, v, d = read_masks(sys.argv[2], model.device)
    sel = (v[int(sys.argv[3])] >= d["cutoff"]).to(model.dtype)
    save({"sep": evaluate_sep(Graph(model), sel)})
