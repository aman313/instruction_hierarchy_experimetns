from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from instruction_hierarchy_experiments.env import get_hf_token

# Qwen publishes the post-trained chat checkpoint as Qwen/Qwen3-8B (not *-Instruct).
MODEL_ALIASES: dict[str, str] = {
    "Qwen/Qwen3-8B-Instruct": "Qwen/Qwen3-8B",
}


def resolve_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def load_qwen3(
    model_name: str,
    *,
    attn_implementation: str | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    resolved_name = resolve_model_name(model_name)
    token = get_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        resolved_name,
        padding_side="left",
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "token": token,
    }
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(resolved_name, **kwargs)
    model.eval()
    return model, tokenizer


def load_qwen3_for_attention(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    return load_qwen3(model_name, attn_implementation="eager")


class Qwen3Generator:
    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 512,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        self.model_name = model_name
        self.resolved_model_name = resolve_model_name(model_name)
        self.max_new_tokens = max_new_tokens
        if model is None or tokenizer is None:
            self.model, self.tokenizer = load_qwen3(model_name)
        else:
            self.model = model
            self.tokenizer = tokenizer
        self.device = next(self.model.parameters()).device

    def format_chat(self, system: str, user: str) -> str:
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

    @torch.no_grad()
    def generate(self, system: str, user: str) -> tuple[str, str]:
        responses, prompts = self.generate_batch([(system, user)])
        return responses[0], prompts[0]

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
    ) -> tuple[list[str], list[str]]:
        if not prompts:
            return [], []

        prompt_texts = [self.format_chat(system, user) for system, user in prompts]
        inputs = self.tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        input_width = inputs["input_ids"].shape[1]

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        responses: list[str] = []
        for i in range(len(prompts)):
            generated_ids = output_ids[i, input_width:]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            responses.append(response.strip())

        return responses, prompt_texts
