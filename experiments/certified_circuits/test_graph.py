"""Tiny deterministic algebra checks. No downloaded checkpoint or data."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from graph import Graph


def test_graph():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    c = Qwen3Config(
        hidden_size=24,
        head_dim=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=32,
        num_hidden_layers=3,
        vocab_size=41,
        attention_dropout=0.0,
    )
    m = Qwen3ForCausalLM(c).double().requires_grad_(False).eval()
    g = Graph(m)
    ids = torch.randint(0, 41, (4, 7))
    y = torch.tensor([[1, 2], [3, 4], [2, 1], [4, 3]])
    x, z, (v, r) = g.pairs(ids)
    ref = (v.roll(2, 0), [a.roll(2, 0) for a in r])
    torch.testing.assert_close(
        z, m(ids, use_cache=False).logits[:, -1].float(), atol=2e-6, rtol=2e-6
    )
    for k in [0, 1]:
        pred, _ = g.forward(x, reference=ref, mask=x.new_full((g.edges,), k))
        torch.testing.assert_close(pred, z if k else z.roll(2, 0), atol=2e-6, rtol=2e-6)
    w = x.clone().requires_grad_(True)
    dv = v - ref[0]
    logits, s = g.forward(w, delta=dv)
    torch.autograd.grad(logits[0, 1], w)
    # Most downstream MLP input from first-layer MLP source, checked with a central difference
    i = 5
    region, _rows, _n = g.blocks(i)
    j = 5
    step = 0.002

    def f(sign):
        return g.forward(x, probe=(i, sign * step * dv[:, j : j + 1]))[0][0, 1]

    diff = (f(1) - f(-1)) / (2 * step)
    torch.testing.assert_close(diff, s[0, region][j], atol=1e-5, rtol=0.02)
    assert g.attribute(ids, y, 5).shape == (2, g.edges)


if __name__ == "__main__":
    test_graph()


def test_vote():
    from discover import certify

    a = torch.arange(1000, dtype=torch.float)[None].repeat(1000, 1)
    order, hits, details = certify(a, p=0.6)
    assert order[0] == 999 and hits[0, 999] == 1000 and hits[0, 0] == 0
    assert all(s["inside"] == s["raw"] and s["abstain"] == 0 for s in details["table"])


def test_cache():
    from natural import stack_cache

    torch.manual_seed(731)
    c = Qwen3Config(
        hidden_size=24,
        head_dim=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=32,
        num_hidden_layers=3,
        vocab_size=41,
    )
    m = Qwen3ForCausalLM(c).eval().requires_grad_(False)
    g = Graph(m)
    a = torch.randint(0, 41, (2, 7))
    b = torch.randint(0, 41, (2, 5))
    nxt = torch.randint(0, 41, (4, 1))
    mask = torch.randint(0, 2, (g.edges,)).float()
    embed = m.model.embed_tokens
    refparts = []
    parts = []
    out = []
    for i, ids in enumerate([a, b]):
        refparts.append({})
        parts.append({})
        _, v = g.forward(embed(ids.flip(0)), capture=True, cache=refparts[-1])
        g.forward(embed(ids), cache=parts[-1], reference=v, mask=mask)
        pre = nxt[2 * i : 2 * i + 2]
        _, z = g.forward(embed(torch.cat((ids.flip(0), pre), 1)), capture=True)
        out.append(
            g.forward(embed(torch.cat((ids, pre), 1)), mask=mask, reference=z)[0]
        )
    pos = torch.tensor([7, 7, 5, 5])[:, None]
    allowed = (torch.arange(8)[None, :] >= 7 - pos)[:, None, None, :]
    _, w = g.forward(
        embed(nxt),
        capture=True,
        cache=stack_cache(refparts),
        positions=pos,
        allowed=allowed,
    )
    pred = g.forward(
        embed(nxt),
        reference=w,
        mask=mask,
        cache=stack_cache(parts),
        positions=pos,
        allowed=allowed,
    )[0]
    torch.testing.assert_close(torch.cat(out), pred, atol=2e-5, rtol=1e-4)
