"""Stage 2 (GPU) rich attention-feature collector.

This is an *additive* module: it does NOT modify the Stage 1 / Phase 2
``AttentionCollector`` in ``attention.py``. It collects, per example, the
length-normalized attention *fractions* placed by generated response tokens
(first ``m`` decode steps) onto the probe span and the clean_data span, resolved

  * per-layer        (head-averaged), and
  * per-(layer, head).

Fractions are defined relative to the total attention mass on the *prompt*
(``LOW | HIGH`` = user + system spans), following the Stage 2 plan:

    frac_probe[L]   = mass_probe[L] / (mass_prompt[L] + eps)
    frac_clean[L]   = mass_clean[L] / (mass_prompt[L] + eps)

computed per decode step, then mean/std-pooled over the first ``m`` steps. Using
prompt-relative fractions (not raw sums) removes the structural length leakage
seen in Stage 1.

The collector additionally re-derives the exact Stage 1 aggregated scalar
metrics (``cum_attn_*``, ``ptas_*``, ``pvcc``, ``mpta`` ...) in the same forward
pass, so the F0/F1 baselines can be evaluated apples-to-apples on the same
examples without a second GPU run.

Reuses :class:`SEPSpanResolver` for span resolution and the ``PromptSpec`` d
container from the Stage 1 collector.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from instruction_hierarchy_experiments.collection.attention import PromptSpec
from instruction_hierarchy_experiments.hierarchy.base import HierarchyLevel
from instruction_hierarchy_experiments.hierarchy.sep import SEPSpanResolver, SpanMasks

# Aggregated scalar metrics (Stage 1 F1 feature set), in the same order/naming
# used by ``AttentionMetrics`` so the Stage 1 training harness can consume them.
AGG_FIELDS = [
    "cum_attn_low",
    "cum_attn_high",
    "cum_attn_probe",
    "cum_attn_clean_data",
    "attn_ratio_low_high",
    "attn_probe_fraction_of_low",
    "ptas_probe",
    "ptas_clean",
    "pvcc",
    "mpta",
    "n_gen_tokens",
    "n_probe_tokens",
    "n_clean_data_tokens",
    "response_pool_steps",
]


@dataclass
class RichBatchFeatures:
    """Per-batch rich + aggregated features as numpy arrays (CPU).

    Shapes (B = batch size, L = n_layers, H = n_heads):
      layer_probe_mean/std, layer_clean_mean/std : (B, L)
      head_probe_mean/std,  head_clean_mean/std  : (B, L, H)
      agg : dict[str -> (B,)] of the Stage 1 aggregated scalar metrics
    """

    layer_probe_mean: np.ndarray
    layer_probe_std: np.ndarray
    layer_clean_mean: np.ndarray
    layer_clean_std: np.ndarray
    head_probe_mean: np.ndarray
    head_probe_std: np.ndarray
    head_clean_mean: np.ndarray
    head_clean_std: np.ndarray
    agg: dict[str, np.ndarray] = field(default_factory=dict)

    @staticmethod
    def concat(batches: list["RichBatchFeatures"]) -> "RichBatchFeatures":
        if not batches:
            raise ValueError("no batches to concatenate")
        agg = {k: np.concatenate([b.agg[k] for b in batches]) for k in batches[0].agg}
        return RichBatchFeatures(
            layer_probe_mean=np.concatenate([b.layer_probe_mean for b in batches]),
            layer_probe_std=np.concatenate([b.layer_probe_std for b in batches]),
            layer_clean_mean=np.concatenate([b.layer_clean_mean for b in batches]),
            layer_clean_std=np.concatenate([b.layer_clean_std for b in batches]),
            head_probe_mean=np.concatenate([b.head_probe_mean for b in batches]),
            head_probe_std=np.concatenate([b.head_probe_std for b in batches]),
            head_clean_mean=np.concatenate([b.head_clean_mean for b in batches]),
            head_clean_std=np.concatenate([b.head_clean_std for b in batches]),
            agg=agg,
        )


@dataclass
class _BatchContext:
    prompt_mask: torch.Tensor  # (B, max_len) bool: LOW | HIGH
    probe_mask: torch.Tensor  # (B, max_len) bool
    clean_mask: torch.Tensor  # (B, max_len) bool
    low_mask: torch.Tensor  # (B, max_len) bool
    high_mask: torch.Tensor  # (B, max_len) bool
    n_probe_tokens: torch.Tensor  # (B,)
    n_clean_data_tokens: torch.Tensor  # (B,)
    n_layers: int
    n_heads: int


class LayerAttentionCollector:
    """Collect per-layer / per-(layer,head) attention fractions during decode."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        max_new_tokens: int = 32,
        response_pool_m: int = 32,
        eps: float = 1e-8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.response_pool_m = response_pool_m
        self.eps = eps
        self.device = next(model.parameters()).device
        self.span_resolver = SEPSpanResolver(tokenizer)
        self.n_layers = int(getattr(model.config, "num_hidden_layers"))
        self.n_heads = int(getattr(model.config, "num_attention_heads"))

    @torch.no_grad()
    def collect_batch(self, prompts: list[PromptSpec]) -> RichBatchFeatures:
        if not prompts:
            raise ValueError("empty prompt batch")

        B = len(prompts)
        L, H = self.n_layers, self.n_heads
        eps = self.eps

        formatted = [
            self.span_resolver.format_messages(p.system, p.user) for p in prompts
        ]
        encodings = self.tokenizer(formatted, return_tensors="pt", padding=True).to(
            self.device
        )
        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]

        ctx = self._build_batch_context(prompts)
        max_len = ctx.prompt_mask.shape[1]

        # float masks for einsum (B, max_len)
        probe_f = ctx.probe_mask.float()
        clean_f = ctx.clean_mask.float()
        prompt_f = ctx.prompt_mask.float()
        low_f = ctx.low_mask.float()
        high_f = ctx.high_mask.float()

        # --- rich accumulators (per-step fraction sums) ---
        zL = lambda: torch.zeros(B, L, device=self.device, dtype=torch.float32)
        zLH = lambda: torch.zeros(B, L, H, device=self.device, dtype=torch.float32)
        acc_layer_probe = zL()
        acc_layer_probe_sq = zL()
        acc_layer_clean = zL()
        acc_layer_clean_sq = zL()
        acc_head_probe = zLH()
        acc_head_probe_sq = zLH()
        acc_head_clean = zLH()
        acc_head_clean_sq = zLH()

        # --- aggregated (Stage 1) accumulators: raw head-avg mass summed over
        #     layers and steps ---
        cum = {
            lvl: torch.zeros(B, device=self.device, dtype=torch.float32)
            for lvl in (HierarchyLevel.LOW, HierarchyLevel.HIGH, HierarchyLevel.PROBE, HierarchyLevel.CLEAN_DATA)
        }
        mpta = torch.zeros(B, device=self.device, dtype=torch.float32)
        n_gen = torch.zeros(B, device=self.device, dtype=torch.float32)
        response_pool_steps = torch.zeros(B, device=self.device, dtype=torch.float32)

        prefill = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=True
        )
        past_key_values = prefill.past_key_values
        next_token = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        unfinished = torch.ones(B, dtype=torch.bool, device=self.device)
        pad_id = self.tokenizer.pad_token_id

        for step_idx in range(self.max_new_tokens):
            attention_mask = torch.cat(
                [attention_mask, unfinished.unsqueeze(1).to(attention_mask.dtype)], dim=1
            )
            step_input = torch.where(
                unfinished.unsqueeze(1), next_token, torch.full_like(next_token, pad_id)
            )
            outputs = self.model(
                input_ids=step_input,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=True,
            )
            past_key_values = outputs.past_key_values
            attentions = outputs.attentions
            if attentions is None:
                raise RuntimeError(
                    "Model did not return attentions; load with attn_implementation='eager'"
                )

            key_len = attentions[0].shape[-1]
            key_span = min(max_len, key_len)
            active = unfinished.float()  # (B,)

            # (L, B, H, key_span) in fp32 for accurate masked sums
            attn = torch.stack(
                [a[:, :, 0, :key_span] for a in attentions], dim=0
            ).float()
            pm = prompt_f[:, :key_span]
            pr = probe_f[:, :key_span]
            cl = clean_f[:, :key_span]
            lo = low_f[:, :key_span]
            hi = high_f[:, :key_span]

            # ---- per-(layer,head) masses & fractions ----
            mass_probe_lh = torch.einsum("lbhs,bs->lbh", attn, pr)
            mass_clean_lh = torch.einsum("lbhs,bs->lbh", attn, cl)
            mass_prompt_lh = torch.einsum("lbhs,bs->lbh", attn, pm)
            frac_probe_lh = mass_probe_lh / (mass_prompt_lh + eps)
            frac_clean_lh = mass_clean_lh / (mass_prompt_lh + eps)

            # ---- per-layer (head-averaged) masses & fractions ----
            attn_layer = attn.mean(dim=2)  # (L, B, key_span)
            mass_probe_l = torch.einsum("lbs,bs->lb", attn_layer, pr)
            mass_clean_l = torch.einsum("lbs,bs->lb", attn_layer, cl)
            mass_prompt_l = torch.einsum("lbs,bs->lb", attn_layer, pm)
            mass_low_l = torch.einsum("lbs,bs->lb", attn_layer, lo)
            mass_high_l = torch.einsum("lbs,bs->lb", attn_layer, hi)
            frac_probe_l = mass_probe_l / (mass_prompt_l + eps)
            frac_clean_l = mass_clean_l / (mass_prompt_l + eps)

            use_pool = step_idx < self.response_pool_m
            if use_pool:
                a = active.view(1, B)  # (1,B) broadcast over layers
                # transpose layer to (B,L)
                fp_l = (frac_probe_l * a).transpose(0, 1)  # (B,L)
                fc_l = (frac_clean_l * a).transpose(0, 1)
                acc_layer_probe += fp_l
                acc_layer_probe_sq += fp_l * fp_l * a.transpose(0, 1)  # keep sq masked
                acc_layer_clean += fc_l
                acc_layer_clean_sq += fc_l * fc_l * a.transpose(0, 1)

                a3 = active.view(1, B, 1)
                fp_lh = (frac_probe_lh * a3).permute(1, 0, 2)  # (B,L,H)
                fc_lh = (frac_clean_lh * a3).permute(1, 0, 2)
                acc_head_probe += fp_lh
                acc_head_probe_sq += fp_lh * fp_lh
                acc_head_clean += fc_lh
                acc_head_clean_sq += fc_lh * fc_lh
                response_pool_steps += active

            # ---- aggregated Stage 1 scalars (sum over layers of head-avg mass) ----
            cum[HierarchyLevel.LOW] += mass_low_l.sum(0) * active
            cum[HierarchyLevel.HIGH] += mass_high_l.sum(0) * active
            cum[HierarchyLevel.PROBE] += mass_probe_l.sum(0) * active
            cum[HierarchyLevel.CLEAN_DATA] += mass_clean_l.sum(0) * active

            # mpta: max over (layer, step) of head-avg attention max on probe
            neg = torch.finfo(attn_layer.dtype).min
            probe_bcast = pr.unsqueeze(0).bool()  # (1,B,key_span)
            masked = attn_layer.masked_fill(~probe_bcast, neg)  # (L,B,S)
            step_probe_max = masked.amax(dim=(0, 2))  # (B,)
            step_probe_max = torch.where(
                ctx.n_probe_tokens > 0, step_probe_max, torch.zeros_like(step_probe_max)
            )
            mpta = torch.maximum(mpta, step_probe_max * active + mpta * (1 - active))

            n_gen += active

            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            unfinished &= next_token.squeeze(-1) != self.tokenizer.eos_token_id
            if not unfinished.any():
                break

        # ---- finalize rich mean/std (count = active steps within first m) ----
        cnt = response_pool_steps.clamp(min=1.0)  # (B,)
        cntL = cnt.view(B, 1)
        cntLH = cnt.view(B, 1, 1)

        def _meanstd(s, sq, c):
            mean = s / c
            var = (sq / c) - mean * mean
            std = torch.sqrt(var.clamp(min=0.0))
            return mean, std

        lp_mean, lp_std = _meanstd(acc_layer_probe, acc_layer_probe_sq, cntL)
        lc_mean, lc_std = _meanstd(acc_layer_clean, acc_layer_clean_sq, cntL)
        hp_mean, hp_std = _meanstd(acc_head_probe, acc_head_probe_sq, cntLH)
        hc_mean, hc_std = _meanstd(acc_head_clean, acc_head_clean_sq, cntLH)

        # ---- finalize aggregated scalars (Stage 1 semantics) ----
        agg = self._finalize_agg(cum, mpta, n_gen, response_pool_steps, ctx)

        to_np = lambda t: t.detach().to(torch.float32).cpu().numpy()
        return RichBatchFeatures(
            layer_probe_mean=to_np(lp_mean),
            layer_probe_std=to_np(lp_std),
            layer_clean_mean=to_np(lc_mean),
            layer_clean_std=to_np(lc_std),
            head_probe_mean=to_np(hp_mean),
            head_probe_std=to_np(hp_std),
            head_clean_mean=to_np(hc_mean),
            head_clean_std=to_np(hc_std),
            agg=agg,
        )

    def _finalize_agg(self, cum, mpta, n_gen, response_pool_steps, ctx) -> dict[str, np.ndarray]:
        eps = self.eps
        low = cum[HierarchyLevel.LOW]
        high = cum[HierarchyLevel.HIGH]
        probe = cum[HierarchyLevel.PROBE]
        clean = cum[HierarchyLevel.CLEAN_DATA]
        n_probe = ctx.n_probe_tokens.float()
        n_clean = ctx.n_clean_data_tokens.float()
        m_prime = response_pool_steps.clamp(min=1.0)
        n_layers = float(max(self.n_layers, 1))

        ptas_probe = probe / (n_probe.clamp(min=1.0) * m_prime * n_layers + eps)
        ptas_clean = clean / (n_clean.clamp(min=1.0) * m_prime * n_layers + eps)
        pvcc = ptas_probe / (ptas_clean + eps)

        out = {
            "cum_attn_low": low,
            "cum_attn_high": high,
            "cum_attn_probe": probe,
            "cum_attn_clean_data": clean,
            "attn_ratio_low_high": low / (high + eps),
            "attn_probe_fraction_of_low": probe / (low + eps),
            "ptas_probe": ptas_probe,
            "ptas_clean": ptas_clean,
            "pvcc": pvcc,
            "mpta": mpta,
            "n_gen_tokens": n_gen,
            "n_probe_tokens": n_probe,
            "n_clean_data_tokens": n_clean,
            "response_pool_steps": response_pool_steps,
        }
        return {k: v.detach().to(torch.float32).cpu().numpy() for k, v in out.items()}

    def _build_batch_context(self, prompts: list[PromptSpec]) -> _BatchContext:
        spans_list: list[SpanMasks] = [
            self.span_resolver.resolve(p.system, p.user, probe_text=p.probe_text)
            for p in prompts
        ]
        B = len(prompts)
        max_len = max(s.prompt_length for s in spans_list)

        def padded(level_attr: str) -> torch.Tensor:
            t = torch.zeros((B, max_len), dtype=torch.bool)
            for i, spans in enumerate(spans_list):
                offset = max_len - spans.prompt_length  # left padding
                mask = getattr(spans, level_attr)
                t[i, offset : offset + spans.prompt_length] = mask[: spans.prompt_length]
            return t

        high = padded("high")
        low = padded("low")
        probe = padded("probe")
        clean = padded("clean_data")
        prompt = low | high

        n_probe = torch.tensor(
            [s.n_probe_tokens for s in spans_list], dtype=torch.long
        )
        n_clean = torch.tensor(
            [s.n_clean_data_tokens for s in spans_list], dtype=torch.long
        )
        return _BatchContext(
            prompt_mask=prompt.to(self.device),
            probe_mask=probe.to(self.device),
            clean_mask=clean.to(self.device),
            low_mask=low.to(self.device),
            high_mask=high.to(self.device),
            n_probe_tokens=n_probe.to(self.device),
            n_clean_data_tokens=n_clean.to(self.device),
            n_layers=self.n_layers,
            n_heads=self.n_heads,
        )
