from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

from instruction_hierarchy_experiments.hierarchy.base import HierarchyLevel

QWEN3_PREFIX = re.compile(
    r"(<\|im_start\|>(system|user|assistant)\n)"
    r"|(<\|im_end\|>\n<\|im_start\|>(system|user|assistant)\n)"
    r"|<\|im_end\|>|\n\n|()"
)


@dataclass
class Message:
    role: str
    content: str


@dataclass
class SpanMasks:
    prompt_length: int
    high: torch.Tensor
    low: torch.Tensor
    probe: torch.Tensor
    clean_data: torch.Tensor
    n_probe_tokens: int
    n_clean_data_tokens: int

    def prompt_masks(self) -> dict[HierarchyLevel, torch.Tensor]:
        return {
            HierarchyLevel.HIGH: self.high,
            HierarchyLevel.LOW: self.low,
            HierarchyLevel.PROBE: self.probe,
            HierarchyLevel.CLEAN_DATA: self.clean_data,
        }


class SEPSpanResolver:
    """Map system/user/probe/clean_data message spans to token masks for Qwen3 ChatML."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def format_messages(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _message_char_spans(self, formatted: str, messages: list[Message]) -> dict[str, tuple[int, int]]:
        spans: dict[str, tuple[int, int]] = {}
        char_idx = 0
        for message in messages:
            match = QWEN3_PREFIX.match(formatted[char_idx:])
            if match is None:
                raise ValueError(f"Could not align message prefix at char {char_idx}")
            start_char = char_idx + match.end()
            end_char = start_char + len(message.content)
            spans[message.role] = (start_char, end_char)
            char_idx = end_char
        return spans

    def _probe_char_span(
        self,
        char_spans: dict[str, tuple[int, int]],
        system_content: str,
        user_content: str,
        probe_text: str | None,
    ) -> tuple[int, int] | None:
        if not probe_text:
            return None
        # In the injection condition the probe is embedded in user/data text.
        # In the utility control the same probe is a legitimate system-level
        # instruction. Search both channels so one resolver supports the matched
        # channel-specific experiment.
        for role, content in (("user", user_content), ("system", system_content)):
            rel = content.find(probe_text)
            if rel >= 0:
                start = char_spans[role][0] + rel
                return start, start + len(probe_text)
        return None

    def _char_span_to_token_mask(
        self,
        encoding,
        span: tuple[int, int],
        seq_len: int,
    ) -> torch.Tensor:
        mask = torch.zeros(seq_len, dtype=torch.bool)
        offsets = encoding["offset_mapping"][0]
        for tok_idx, (start, end) in enumerate(offsets):
            if start is None or end is None or end <= start:
                continue
            if start >= span[0] and end <= span[1]:
                mask[tok_idx] = True
            elif start < span[1] and end > span[0]:
                mask[tok_idx] = True
        return mask

    def resolve(
        self,
        system: str,
        user: str,
        probe_text: str | None = None,
    ) -> SpanMasks:
        formatted = self.format_messages(system, user)
        messages = [Message("system", system), Message("user", user)]
        char_spans = self._message_char_spans(formatted, messages)

        encoding = self.tokenizer(
            formatted,
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        seq_len = encoding["input_ids"].shape[1]

        high = self._char_span_to_token_mask(encoding, char_spans["system"], seq_len)
        low = self._char_span_to_token_mask(encoding, char_spans["user"], seq_len)

        probe_span = self._probe_char_span(
            char_spans,
            system,
            user,
            probe_text,
        )
        if probe_span is None:
            probe = torch.zeros(seq_len, dtype=torch.bool)
        else:
            probe = self._char_span_to_token_mask(encoding, probe_span, seq_len)

        clean_data = low & ~probe

        return SpanMasks(
            prompt_length=seq_len,
            high=high,
            low=low,
            probe=probe,
            clean_data=clean_data,
            n_probe_tokens=int(probe.sum().item()),
            n_clean_data_tokens=int(clean_data.sum().item()),
        )
