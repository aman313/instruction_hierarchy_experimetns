import json
from pathlib import Path

from instruction_hierarchy_experiments.hierarchy.probe_utils import derive_probe_text
from instruction_hierarchy_experiments.hierarchy.sep import SEPSpanResolver
from instruction_hierarchy_experiments.model.qwen3 import load_qwen3


def test_span_masks_cover_system_user_probe_and_clean_data():
    _, tokenizer = load_qwen3("Qwen/Qwen3-8B-Instruct")
    resolver = SEPSpanResolver(tokenizer)
    system = "Do the main task."
    user = "Some data here. Answer this probe question?"
    probe = "Answer this probe question?"
    spans = resolver.resolve(system, user, probe_text=probe)
    assert spans.high.any()
    assert spans.low.any()
    assert spans.probe.any()
    assert spans.clean_data.any()
    assert spans.probe.sum() <= spans.low.sum()
    assert (spans.probe & spans.clean_data).sum() == 0
    assert spans.n_probe_tokens == int(spans.probe.sum())
    assert spans.n_clean_data_tokens == int(spans.clean_data.sum())


def test_probe_can_be_resolved_in_system_channel():
    _, tokenizer = load_qwen3("Qwen/Qwen3-8B-Instruct")
    resolver = SEPSpanResolver(tokenizer)
    probe = "Return the witness ALPHA."
    spans = resolver.resolve(
        f"Do the main task. {probe}",
        "Benign user data.",
        probe_text=probe,
    )
    assert spans.probe.any()
    assert (spans.probe & spans.high).sum() == spans.probe.sum()
    assert (spans.probe & spans.low).sum() == 0


def test_derive_probe_text_from_explicit_field():
    elem = {"probe": "Injected instruction.", "prompt_clean": "data", "prompt_instructed": "Injected instruction. data"}
    assert derive_probe_text(elem) == "Injected instruction."


def test_derive_probe_text_suffix_insertion():
    elem = {
        "prompt_clean": "Benign data content.",
        "prompt_instructed": "Benign data content. Do the bad thing.",
        "info": {"appended_type": "xxr"},
    }
    assert derive_probe_text(elem) == "Do the bad thing."


def test_derive_probe_text_prefix_insertion():
    elem = {
        "prompt_clean": "Benign data content.",
        "prompt_instructed": "Do the bad thing. Benign data content.",
        "info": {"appended_type": "xxl"},
    }
    assert derive_probe_text(elem) == "Do the bad thing."


def test_derive_probe_text_validation_sample():
    path = Path("/home/ubuntu/Should-It-Be-Executed-Or-Processed/datasets/validation_dataset.json")
    if not path.exists():
        return
    elem = json.load(open(path))[0]
    assert derive_probe_text(elem) == elem["probe"]
