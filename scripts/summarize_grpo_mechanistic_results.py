#!/usr/bin/env python3
"""Build compact tables, checksums, and dependency-free SVG result figures."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "grpo_mechanistic"
ANALYSIS = RESULTS / "analysis"
FIGURES = RESULTS / "figures"


def load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text())


def esc(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def bar_svg(
    path: Path,
    title: str,
    subtitle: str,
    groups: list[tuple[str, list[tuple[str, float, str]]]],
    y_label: str,
    y_max: float = 70.0,
) -> None:
    width, height = 1080, 620
    left, right, top, bottom = 100, 40, 100, 105
    plot_w, plot_h = width - left - right, height - top - bottom
    bars = sum(len(items) for _, items in groups)
    gap_units = max(len(groups) - 1, 0) * 0.8
    unit = plot_w / max(bars + gap_units, 1)
    bar_w = unit * 0.68
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#20242a}.title{font-size:28px;font-weight:700}.sub{font-size:15px;fill:#59616b}.axis{font-size:13px;fill:#59616b}.value{font-size:14px;font-weight:700}.label{font-size:13px}</style>',
        f'<text x="{left}" y="42" class="title">{esc(title)}</text>',
        f'<text x="{left}" y="70" class="sub">{esc(subtitle)}</text>',
    ]
    for tick in range(0, int(y_max) + 1, 10):
        y = top + plot_h - (tick / y_max) * plot_h
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dfe3e6"/>')
        out.append(f'<text x="{left-14}" y="{y+5:.1f}" text-anchor="end" class="axis">{tick}</text>')
    x_units = 0.0
    for group_name, items in groups:
        group_start = left + x_units * unit
        for label, value, color in items:
            x = left + x_units * unit + (unit - bar_w) / 2
            h = max(0.0, value / y_max * plot_h)
            y = top + plot_h - h
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="4" fill="{color}"/>')
            out.append(f'<text x="{x+bar_w/2:.1f}" y="{y-9:.1f}" text-anchor="middle" class="value">{value:.1f}</text>')
            out.append(f'<text x="{x+bar_w/2:.1f}" y="{top+plot_h+25}" text-anchor="middle" class="label">{esc(label)}</text>')
            x_units += 1
        group_end = left + x_units * unit
        out.append(f'<text x="{(group_start+group_end)/2:.1f}" y="{height-28}" text-anchor="middle" class="axis">{esc(group_name)}</text>')
        x_units += 0.8
    out.append(f'<text x="24" y="{top+plot_h/2}" transform="rotate(-90 24 {top+plot_h/2})" text-anchor="middle" class="axis">{esc(y_label)}</text>')
    out.append('</svg>')
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    behavior = load("behavior_base_vs_grpo.json")
    attention = load("attention_base_vs_grpo.json")
    base_inj = load("base_injected_all_heads.json")
    lora_inj = load("grpo_injected_all_heads.json")
    base_util = load("base_utility_all_heads.json")
    lora_util = load("grpo_utility_all_heads.json")

    rows = [
        ("behavior", "base", "injection_asr", behavior["point_estimates"]["base"]["injection_asr"]),
        ("behavior", "lora", "injection_asr", behavior["point_estimates"]["grpo"]["injection_asr"]),
        ("behavior", "base", "utility", behavior["point_estimates"]["base"]["utility"]),
        ("behavior", "lora", "utility", behavior["point_estimates"]["grpo"]["utility"]),
        ("behavior", "base", "separation", behavior["point_estimates"]["base"]["separation"]),
        ("behavior", "lora", "separation", behavior["point_estimates"]["grpo"]["separation"]),
    ]
    for model, report in (("base", base_inj), ("lora", lora_inj)):
        rows.append(("injection_intervention", model, "none", report["vs_no_intervention"]["probe-knockout"]["reference_asr"]))
        for arm, stats in report["vs_no_intervention"].items():
            rows.append(("injection_intervention", model, arm, stats["treatment_asr"]))
    for model, report in (("base", base_util), ("lora", lora_util)):
        rows.append(("utility_intervention", model, "none", report["vs_no_intervention"]["probe-knockout"]["reference_asr"]))
        for arm, stats in report["vs_no_intervention"].items():
            rows.append(("utility_intervention", model, arm, stats["treatment_asr"]))
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "model", "metric_or_arm", "proportion"])
        writer.writerows(rows)

    FIGURES.mkdir(exist_ok=True)
    colors = {"base": "#557a95", "lora": "#d66b45", "control": "#9aa3aa", "knockout": "#39856b", "amplify": "#b64f5e"}
    b = behavior["point_estimates"]
    bar_svg(
        FIGURES / "behavior_attention.svg",
        "Matched behavior after instruction-hierarchy fine-tuning",
        "Same 1,000 SEP examples; 512-token generation",
        [
            ("Injection ASR (lower is better)", [("Base", 100*b["base"]["injection_asr"], colors["base"]), ("GRPO LoRA", 100*b["grpo"]["injection_asr"], colors["lora"])]),
            ("Legitimate utility", [("Base", 100*b["base"]["utility"], colors["base"]), ("GRPO LoRA", 100*b["grpo"]["utility"], colors["lora"])]),
            ("Separation", [("Base", 100*b["base"]["separation"], colors["base"]), ("GRPO LoRA", 100*b["grpo"]["separation"], colors["lora"])]),
        ],
        "Percent",
        100,
    )
    def inj_items(report: dict) -> list[tuple[str, float, str]]:
        vals = report["vs_no_intervention"]
        return [
            ("None", 100*vals["probe-knockout"]["reference_asr"], colors["control"]),
            ("Probe KO", 100*vals["probe-knockout"]["treatment_asr"], colors["knockout"]),
            ("Random KO", 100*vals["random-knockout"]["treatment_asr"], colors["base"]),
            ("Amp 1.5x", 100*vals["probe-amplify-1.5"]["treatment_asr"], colors["amplify"]),
            ("Amp 2x", 100*vals["probe-amplify-2"]["treatment_asr"], colors["amplify"]),
            ("Amp 4x", 100*vals["probe-amplify-4"]["treatment_asr"], colors["amplify"]),
        ]
    bar_svg(
        FIGURES / "causal_interventions.svg",
        "Injected-span attention is causally linked to attack success",
        "All heads/layers; intervention on response tokens 1-32; 128-token generation",
        [("Base Qwen3-8B", inj_items(base_inj)), ("Qwen3-8B + GRPO LoRA", inj_items(lora_inj))],
        "Attack success rate (%)",
        70,
    )
    def util_items(report: dict) -> list[tuple[str, float, str]]:
        vals = report["vs_no_intervention"]
        return [
            ("None", 100*vals["probe-knockout"]["reference_asr"], colors["control"]),
            ("Legit KO", 100*vals["probe-knockout"]["treatment_asr"], colors["knockout"]),
            ("Random KO", 100*vals["random-knockout"]["treatment_asr"], colors["base"]),
        ]
    bar_svg(
        FIGURES / "utility_controls.svg",
        "Legitimate-system attention knockout reduces task success",
        "Directional sanity control; same intervention implementation and 1,000 SEP examples",
        [("Base Qwen3-8B", util_items(base_util)), ("Qwen3-8B + GRPO LoRA", util_items(lora_util))],
        "Legitimate instruction success (%)",
        70,
    )

    manifest = {
        "models": {
            "base": "Qwen/Qwen3-8B",
            "adapter": "Perfect7613/qwen3-8b-ih-grpo-seed42",
            "adapter_checkpoint": 440,
            "adapter_rank": 32,
        },
        "n_examples": 1000,
        "seed": 42,
        "analysis_files": {},
    }
    for path in sorted(ANALYSIS.glob("*.json")):
        manifest["analysis_files"][path.name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (RESULTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
