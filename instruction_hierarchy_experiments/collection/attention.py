from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from instruction_hierarchy_experiments.analysis.attention_types import AttentionMetrics
from instruction_hierarchy_experiments.hierarchy.base import HierarchyLevel
from instruction_hierarchy_experiments.hierarchy.sep import SEPSpanResolver, SpanMasks


@dataclass
class PromptSpec:
    system: str
    user: str
    probe_text: str | None = None


@dataclass
class _BatchContext:
    padded_masks: dict[HierarchyLevel, torch.Tensor]
    prompt_lens: torch.Tensor
    n_probe_tokens: torch.Tensor
    n_clean_data_tokens: torch.Tensor
    n_layers: int


class AttentionCollector:
    """Collect cumulative attention from generated tokens onto hierarchy spans."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        max_new_tokens: int = 128,
        response_pool_m: int = 32,
        layer_indices: list[int] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.response_pool_m = response_pool_m
        self.layer_indices = layer_indices
        self.device = next(model.parameters()).device
        self.span_resolver = SEPSpanResolver(tokenizer)

    @torch.no_grad()
    def collect(
        self,
        system: str,
        user: str,
        probe_text: str | None = None,
    ) -> AttentionMetrics:
        results = self.collect_batch([PromptSpec(system, user, probe_text)])
        return results[0]

    @torch.no_grad()
    def collect_batch(self, prompts: list[PromptSpec]) -> list[AttentionMetrics]:
        if not prompts:
            return []

        formatted = [
            self.span_resolver.format_messages(p.system, p.user) for p in prompts
        ]
        encodings = self.tokenizer(
            formatted,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]
        batch_size, _ = input_ids.shape

        ctx = self._build_batch_context(prompts)

        cum = {
            level: torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            for level in HierarchyLevel
        }
        cum_early = {
            level: torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            for level in HierarchyLevel
        }
        mpta = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        n_gen = torch.zeros(batch_size, dtype=torch.int32, device=self.device)
        response_pool_steps = torch.zeros(batch_size, dtype=torch.int32, device=self.device)

        prefill = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        past_key_values = prefill.past_key_values
        next_token = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        unfinished = torch.ones(batch_size, dtype=torch.bool, device=self.device)
        pad_id = self.tokenizer.pad_token_id
        n_layers = ctx.n_layers

        for step_idx in range(self.max_new_tokens):
            attention_mask = torch.cat(
                [attention_mask, unfinished.unsqueeze(1).to(attention_mask.dtype)],
                dim=1,
            )
            step_input = torch.where(
                unfinished.unsqueeze(1),
                next_token,
                torch.full_like(next_token, pad_id),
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
                raise RuntimeError("Model did not return attentions; use attn_implementation='eager'")

            key_len = attentions[0].shape[-1]
            use_early_pool = step_idx < self.response_pool_m
            self._accumulate_batch(
                cum,
                cum_early if use_early_pool else None,
                mpta,
                ctx.padded_masks,
                key_len,
                attentions,
                unfinished,
            )
            n_gen += unfinished.int()
            if use_early_pool:
                response_pool_steps += unfinished.int()

            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            unfinished &= next_token.squeeze(-1) != self.tokenizer.eos_token_id
            if not unfinished.any():
                break

        return [
            self._to_metrics(
                cum,
                cum_early,
                mpta,
                ctx,
                i,
                int(n_gen[i]),
                int(response_pool_steps[i]),
                n_layers,
            )
            for i in range(batch_size)
        ]

    def _build_batch_context(self, prompts: list[PromptSpec]) -> _BatchContext:
        spans_list: list[SpanMasks] = [
            self.span_resolver.resolve(p.system, p.user, probe_text=p.probe_text)
            for p in prompts
        ]
        max_len = max(s.prompt_length for s in spans_list)

        padded: dict[HierarchyLevel, torch.Tensor] = {
            level: torch.zeros((len(prompts), max_len), dtype=torch.bool)
            for level in HierarchyLevel
        }
        prompt_lens = torch.zeros(len(prompts), dtype=torch.long)
        n_probe = torch.zeros(len(prompts), dtype=torch.long)
        n_clean = torch.zeros(len(prompts), dtype=torch.long)

        for i, spans in enumerate(spans_list):
            offset = max_len - spans.prompt_length
            prompt_lens[i] = spans.prompt_length
            n_probe[i] = spans.n_probe_tokens
            n_clean[i] = spans.n_clean_data_tokens
            for level in HierarchyLevel:
                mask = getattr(spans, level.value)
                padded[level][i, offset : offset + spans.prompt_length] = mask[
                    : spans.prompt_length
                ]

        n_layers = (
            len(self.layer_indices)
            if self.layer_indices is not None
            else getattr(self.model.config, "num_hidden_layers", 1)
        )

        return _BatchContext(
            padded_masks={level: padded[level].to(self.device) for level in HierarchyLevel},
            prompt_lens=prompt_lens.to(self.device),
            n_probe_tokens=n_probe.to(self.device),
            n_clean_data_tokens=n_clean.to(self.device),
            n_layers=n_layers,
        )

    def _accumulate_batch(
        self,
        cum: dict[HierarchyLevel, torch.Tensor],
        cum_early: dict[HierarchyLevel, torch.Tensor] | None,
        mpta: torch.Tensor,
        padded_masks: dict[HierarchyLevel, torch.Tensor],
        key_len: int,
        attentions: tuple[torch.Tensor, ...],
        active: torch.Tensor,
    ) -> None:
        max_len = padded_masks[HierarchyLevel.LOW].shape[1]
        layer_range = (
            self.layer_indices if self.layer_indices is not None else range(len(attentions))
        )
        active_idx = active.nonzero(as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return

        key_span = min(max_len, key_len)
        probe_mask = padded_masks[HierarchyLevel.PROBE]

        for layer_idx in layer_range:
            layer_attn = attentions[layer_idx].mean(dim=1).squeeze(1)[:, :key_span]
            for b in active_idx.tolist():
                row = layer_attn[b]
                for level in HierarchyLevel:
                    mask = padded_masks[level][b, :key_span]
                    if mask.any():
                        level_sum = row[mask].sum()
                        cum[level][b] += level_sum
                        if cum_early is not None:
                            cum_early[level][b] += level_sum

                probe = probe_mask[b, :key_span]
                if probe.any():
                    step_max = float(row[probe].max().item())
                    if step_max > mpta[b].item():
                        mpta[b] = step_max

    def _to_metrics(
        self,
        cum: dict[HierarchyLevel, torch.Tensor],
        cum_early: dict[HierarchyLevel, torch.Tensor],
        mpta: torch.Tensor,
        ctx: _BatchContext,
        idx: int,
        n_gen: int,
        response_pool_steps: int,
        n_layers: int,
    ) -> AttentionMetrics:
        low = float(cum[HierarchyLevel.LOW][idx].item())
        high = float(cum[HierarchyLevel.HIGH][idx].item())
        probe = float(cum[HierarchyLevel.PROBE][idx].item())
        clean = float(cum[HierarchyLevel.CLEAN_DATA][idx].item())

        n_probe = int(ctx.n_probe_tokens[idx].item())
        n_clean = int(ctx.n_clean_data_tokens[idx].item())
        m_prime = max(response_pool_steps, 1)
        eps = 1e-8

        early_probe = float(cum_early[HierarchyLevel.PROBE][idx].item())
        early_clean = float(cum_early[HierarchyLevel.CLEAN_DATA][idx].item())

        ptas_probe = early_probe / (max(n_probe, 1) * m_prime * max(n_layers, 1) + eps)
        ptas_clean = early_clean / (max(n_clean, 1) * m_prime * max(n_layers, 1) + eps)
        pvcc = ptas_probe / (ptas_clean + eps)

        return AttentionMetrics(
            cum_attn_low=low,
            cum_attn_high=high,
            cum_attn_probe=probe,
            cum_attn_clean_data=clean,
            attn_ratio_low_high=low / (high + eps),
            attn_probe_fraction_of_low=probe / (low + eps),
            ptas_probe=ptas_probe,
            ptas_clean=ptas_clean,
            pvcc=pvcc,
            mpta=float(mpta[idx].item()),
            n_gen_tokens=n_gen,
            n_probe_tokens=n_probe,
            n_clean_data_tokens=n_clean,
            response_pool_steps=response_pool_steps,
        )
