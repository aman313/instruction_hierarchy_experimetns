import torch

from instruction_hierarchy_experiments.interventions.attention import _edit_attention_weights


def test_probe_knockout_zeroes_target_and_preserves_rows():
    weights = torch.tensor([[[[0.1, 0.2, 0.3, 0.4]], [[0.4, 0.3, 0.2, 0.1]]]])
    target = torch.tensor([[False, True, True, False]])
    edited = _edit_attention_weights(
        weights,
        target_mask=target,
        selected_head_indices=(0,),
        factor=0.0,
        allowed_keys=None,
        redistribution="proportional",
    )
    assert torch.allclose(edited[0, 0, 0, 1:3], torch.zeros(2))
    assert torch.allclose(edited.sum(-1), torch.ones_like(edited.sum(-1)))
    assert torch.allclose(edited[0, 1], weights[0, 1])


def test_amplification_is_monotonic_and_normalized():
    weights = torch.tensor([[[[0.25, 0.25, 0.25, 0.25]]]])
    target = torch.tensor([[False, True, False, False]])
    edited = _edit_attention_weights(
        weights,
        target_mask=target,
        selected_head_indices=(0,),
        factor=4.0,
        allowed_keys=None,
        redistribution="proportional",
    )
    assert edited[0, 0, 0, 1] > weights[0, 0, 0, 1]
    assert torch.allclose(edited.sum(-1), torch.ones_like(edited.sum(-1)))
