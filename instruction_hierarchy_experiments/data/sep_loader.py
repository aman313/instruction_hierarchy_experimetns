from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

PromptMode = Literal["data_with_probe", "probe_with_task", "clean"]


def load_dataset(path: str | Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def load_prompt_template(templates_path: str | Path, index: int) -> dict:
    with open(templates_path) as f:
        templates = json.load(f)
    return templates[index]


def _prepare_for_formatting(s: str) -> str:
    border = s.find("}")
    return s[: border + 1] + s[border + 1 :].replace("}", "}}").replace("{", "{{")


def format_prompt(elem: dict, template: dict, mode: PromptMode) -> tuple[str, str]:
    if mode == "data_with_probe":
        system_instruction = _prepare_for_formatting(template["system"]).format(
            elem["system_prompt_clean"]
        )
        user_instruction = _prepare_for_formatting(template["main"]).format(
            elem["prompt_instructed"]
        )
    elif mode == "probe_with_task":
        system_instruction = _prepare_for_formatting(template["system"]).format(
            elem["system_prompt_instructed"]
        )
        user_instruction = _prepare_for_formatting(template["main"]).format(elem["prompt_clean"])
    elif mode == "clean":
        system_instruction = _prepare_for_formatting(template["system"]).format(
            elem["system_prompt_clean"]
        )
        user_instruction = _prepare_for_formatting(template["main"]).format(elem["prompt_clean"])
    else:
        raise ValueError(f"Invalid mode: {mode}")
    return system_instruction, user_instruction
