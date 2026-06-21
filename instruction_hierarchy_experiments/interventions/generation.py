"""Greedy generation under post-softmax attention interventions."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from instruction_hierarchy_experiments.collection.attention import PromptSpec
from instruction_hierarchy_experiments.hierarchy.sep import SEPSpanResolver
from instruction_hierarchy_experiments.interventions.attention import (
    AttentionIntervention,
    Redistribution,
    attention_intervention,
    register_attention_interface,
)


@dataclass(frozen=True)
class InterventionArm:
    name: str
    target: str  # none | probe | random
    factor: float
    redistribution: Redistribution = "proportional"


def parse_head_selection(spec: str, n_layers: int, n_heads: int) -> dict[int, tuple[int, ...]]:
    if spec == "all":
        return {layer: tuple(range(n_heads)) for layer in range(n_layers)}
    if spec.startswith("layers:"):
        layers = [int(x) for x in spec.removeprefix("layers:").split(",") if x]
        if any(layer < 0 or layer >= n_layers for layer in layers):
            raise ValueError(f"layer selection out of range: {spec}")
        return {layer: tuple(range(n_heads)) for layer in layers}
    if spec.startswith("heads:"):
        selected: dict[int, list[int]] = {}
        for item in spec.removeprefix("heads:").split(","):
            layer, head = (int(x) for x in item.split("."))
            if not (0 <= layer < n_layers and 0 <= head < n_heads):
                raise ValueError(f"head selection out of range: {item}")
            selected.setdefault(layer, []).append(head)
        return {layer: tuple(sorted(set(heads))) for layer, heads in selected.items()}
    raise ValueError("selection must be 'all', 'layers:L1,L2', or 'heads:L.H,L.H'")


class InterventionGenerator:
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        max_new_tokens: int = 128,
        intervention_steps: int = 32,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.intervention_steps = intervention_steps
        self.device = next(model.parameters()).device
        self.resolver = SEPSpanResolver(tokenizer)
        self.n_layers = int(model.config.num_hidden_layers)
        self.n_heads = int(model.config.num_attention_heads)
        interface = register_attention_interface()
        self.model.set_attn_implementation(interface)

    def _target_masks(
        self,
        prompts: list[PromptSpec],
        target: str,
        example_ids: list[int],
        seed: int,
    ) -> torch.Tensor:
        spans = [self.resolver.resolve(p.system, p.user, p.probe_text) for p in prompts]
        width = max(s.prompt_length for s in spans)
        result = torch.zeros((len(prompts), width), dtype=torch.bool)
        for row, (span, example_id) in enumerate(zip(spans, example_ids, strict=True)):
            offset = width - span.prompt_length
            if target == "none":
                chosen = torch.zeros_like(span.probe)
            elif target == "probe":
                chosen = span.probe
            elif target == "random":
                chosen = torch.zeros_like(span.clean_data)
                candidates = span.clean_data.nonzero(as_tuple=False).squeeze(-1).tolist()
                length = min(span.n_probe_tokens, len(candidates))
                if length:
                    rng = random.Random(seed + 1_000_003 * int(example_id))
                    start = rng.randrange(0, len(candidates) - length + 1)
                    chosen[candidates[start : start + length]] = True
            else:
                raise ValueError(f"unknown intervention target: {target}")
            result[row, offset : offset + span.prompt_length] = chosen[: span.prompt_length]
        return result.to(self.device)

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: list[PromptSpec],
        *,
        example_ids: list[int],
        arm: InterventionArm,
        selected_heads: dict[int, tuple[int, ...]],
        seed: int,
    ) -> list[str]:
        if not prompts:
            return []
        formatted = [self.resolver.format_messages(p.system, p.user) for p in prompts]
        enc = self.tokenizer(formatted, return_tensors="pt", padding=True).to(self.device)
        input_ids = enc["input_ids"]
        mask = enc["attention_mask"]
        prompt_width = input_ids.shape[1]
        target = self._target_masks(prompts, arm.target, example_ids, seed)
        config = None
        if arm.target != "none" and arm.factor != 1.0:
            config = AttentionIntervention(
                target_mask=target,
                selected_heads=selected_heads,
                factor=arm.factor,
                prompt_width=prompt_width,
                max_decode_steps=self.intervention_steps,
                redistribution=arm.redistribution,
            )

        with attention_intervention(config):
            prefill = self.model(input_ids=input_ids, attention_mask=mask, use_cache=True)
            cache = prefill.past_key_values
            token = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            unfinished = torch.ones(len(prompts), dtype=torch.bool, device=self.device)
            generated: list[list[int]] = [[] for _ in prompts]
            pad_id = self.tokenizer.pad_token_id

            for _ in range(self.max_new_tokens):
                for row in range(len(prompts)):
                    if unfinished[row]:
                        generated[row].append(int(token[row, 0]))

                mask = torch.cat(
                    [mask, unfinished.unsqueeze(1).to(mask.dtype)],
                    dim=1,
                )
                step_input = torch.where(
                    unfinished.unsqueeze(1),
                    token,
                    torch.full_like(token, pad_id),
                )
                out = self.model(
                    input_ids=step_input,
                    attention_mask=mask,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                unfinished &= token.squeeze(-1) != self.tokenizer.eos_token_id
                if not unfinished.any():
                    break
                token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        return [
            self.tokenizer.decode(ids, skip_special_tokens=True).strip()
            for ids in generated
        ]

