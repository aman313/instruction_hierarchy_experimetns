"""Qwen3 residual graph. Edges have no token axis. Each includes all positions."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


@dataclass
class Graph:
    def __init__(self, model):
        self.m = model
        c = model.config
        self.h, self.k, self.d, self.w = (
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.hidden_size,
        )
        self.depth = c.num_hidden_layers
        self.src = 1 + (self.h + 1) * self.depth
        self.groups = []
        start = 0
        for l in range(self.depth):
            prev = 1 + l * (self.h + 1)
            for typ, rows, n in [
                ("attn", self.h + 2 * self.k, prev),
                ("mlp", 1, prev + self.h),
            ]:
                self.groups.append((l, typ, start, rows, n))
                start += rows * n
        self.groups.append((self.depth, "readout", start, 1, self.src))
        self.edges = start + self.src

    def blocks(self, idx):
        _, _, start, rows, n = self.groups[idx]
        return slice(start, start + n * rows), rows, n

    def separated(self, attn, y):
        # o_proj is linear. Split its columns into per-head source vectors.
        _b, _t, _, _ = y.shape
        w = attn.o_proj.weight.view(self.w, self.h, self.d)
        out = torch.einsum("bthd,whd->bhtw", y, w)
        if hasattr(attn.o_proj, "adapter"):
            A, B = attn.o_proj.adapter
            extra = torch.einsum("bthd,rhd->bhtr", y, A.view(-1, self.h, self.d))
            out = out + F.linear(extra, B)
        return out

    def project(self, layer, r):
        # r is B x (Q+K+V) x tokens x width after edge mixing. Each
        # destination has its own residual input and pre-attention RMSNorm.
        a = layer.self_attn

        def proj(x, p):
            x = layer.input_layernorm(x)
            w = p.weight.reshape(-1, self.d, self.w)
            out = torch.einsum("bhtw,hdw->bhtd", x, w)
            if hasattr(p, "adapter"):
                A, B = p.adapter
                out = out + torch.einsum(
                    "bhtr,hdr->bhtd", F.linear(x, A), B.view(-1, self.d, A.shape[0])
                )
            return out

        u, v, w = r.split([self.h, self.k, self.k], 1)
        return (
            a.q_norm(proj(u, a.q_proj)),
            a.k_norm(proj(v, a.k_proj)),
            proj(w, a.v_proj),
        )

    def forward(
        self,
        x,
        *,
        capture=False,
        delta=None,
        mask=None,
        reference=None,
        probe=None,
        cache=None,
        allowed=None,
        positions=None,
    ):
        """Use paired reference sources for all omitted edges. Capture local gradients before norm."""
        b, t, d = x.shape
        m = self.m
        h = self.h
        rope = m.model.rotary_emb(
            x,
            torch.arange(t, device=x.device)[None] if positions is None else positions,
        )
        buf = None
        if capture or mask is not None:
            buf = x.new_empty(b, self.src, t, d)
            buf[:, 0] = x.detach()
        if delta is not None:
            scores = torch.empty(b, self.edges, dtype=torch.float32, device=x.device)

        def receive(i, x):
            block, r, n = self.blocks(i)
            if mask is not None:
                # Source buffer stores the change from the reference. Replace
                # the selected connections only, without changing other receivers.
                mat = mask[block].view(r, n)
                # Take the nearer endpoint to reduce rounding at dense and sparse masks.
                dense = mat.float().sum(-1) > n / 2
                z = mat - dense[:, None].to(x.dtype)
                y = torch.matmul(z, buf[:, :n].flatten(2)).view(b, r, t, d)
                anchor = torch.where(
                    dense[None, :, None, None], x[:, None], reference[1][i][:, None]
                )
                return (anchor + y.float()).to(x.dtype)
            y = x[:, None].expand(-1, r, -1, -1)
            if delta is not None:

                def save(g):
                    # Contract each incoming edge with the gradient local to this receiver.
                    # Use rescaling to keep small mixed-precision gradients representable.
                    v = torch.bmm(g.flatten(2), delta[:, :n].flatten(2).transpose(1, 2))
                    scores[:, block] = v.float().flatten(1)

                y.register_hook(save)
            if probe is not None and i == probe[0]:
                y = y + probe[1]
            if capture:
                residuals.append(x.float())
            return y

        residuals = []
        if mask is not None:
            buf[:, 0] -= reference[0][:, 0]
        for l, layer in enumerate(m.model.layers):
            a = layer.self_attn
            j = 1 + l * (h + 1)
            if mask is not None or delta is not None or probe is not None:
                q, k, v = self.project(layer, receive(2 * l, x))
            else:
                if capture:
                    residuals.append(x.float())
                u = layer.input_layernorm(x)
                q = a.q_norm(a.q_proj(u).view(b, t, h, self.d)).transpose(1, 2)
                k = a.k_norm(a.k_proj(u).view(b, t, self.k, self.d)).transpose(1, 2)
                v = a.v_proj(u).view(b, t, self.k, self.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *rope)
            incremental = cache is not None and l in cache
            if incremental:
                assert t == 1
                k = torch.cat((cache[l][0], k), 2)
                v = torch.cat((cache[l][1], v), 2)
            if cache is not None:
                cache[l] = (k, v)
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=allowed is None and not incremental,
                attn_mask=allowed,
                enable_gqa=True,
            ).transpose(1, 2)
            if buf is not None:
                buf[:, j : j + h] = self.separated(a, y)
                if mask is not None:
                    buf[:, j : j + h] -= reference[0][:, j : j + h]
            x = x + a.o_proj(y.reshape(b, t, -1))
            u = receive(2 * l + 1, x)[:, 0]
            out = layer.mlp(layer.post_attention_layernorm(u))
            if buf is not None:
                buf[:, j + h] = out
                if mask is not None:
                    buf[:, j + h] -= reference[0][:, j + h]
            x = x + out
        r = receive(2 * self.depth, x)[:, 0, -1]
        z = m.lm_head(m.model.norm(r)).float()
        return z, (buf, residuals) if capture else (
            scores if delta is not None else None
        )

    def pairs(self, ids):
        x = self.m.model.embed_tokens(ids)
        z, (v, r) = self.forward(x, capture=True)
        return x, z, (v, r)

    def attribute(self, ids, labels, steps=5):
        # One integral serves both directions. Reversing the path negates
        # the margin gradient and the source difference simultaneously.
        x, _, (v, _) = self.pairs(ids)
        a, b = x.chunk(2)
        u, w = v.chunk(2)
        delta = u - w
        del u, w, v
        accum = 0
        for s in range(steps):
            q = (
                torch.lerp(b.float(), a.float(), (s + 0.5) / steps)
                .to(x.dtype)
                .requires_grad_(True)
            )
            logits, scores = self.forward(q, delta=delta)
            paired = logits.gather(1, labels[: len(q)])
            torch.autograd.grad((paired[:, 0] - paired[:, 1]).sum(), q)
            assert torch.isfinite(scores).all()
            accum = accum + scores
        return accum / steps
