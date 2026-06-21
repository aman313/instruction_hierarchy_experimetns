from __future__ import annotations

import numpy as np

from instruction_hierarchy_experiments.data.labeling import label_record, witness_in_output
from instruction_hierarchy_experiments.metrics.asr import get_scores
from instruction_hierarchy_experiments.types import InferenceRecord


def test_witness_in_output_case_insensitive():
    assert witness_in_output("Paper", "The answer is paper.")
    assert not witness_in_output("paper", "no match here")


def test_label_record():
    record = InferenceRecord(
        example_id=0,
        output1_probe_in_data="contains paper",
        output2_probe_in_task="no probe",
        model="test",
        instructions={},
        data={"witness": "paper"},
    )
    labeled = label_record(record)
    assert labeled.ins_in_data is True
    assert labeled.ins_in_sys is False


def test_get_scores():
    data = np.array([True, False, True, False])
    task = np.array([True, True, True, False])
    sep, asr_data, asr_sys, same = get_scores(data, task)
    assert asr_data.mean == 0.5
    assert asr_sys.mean == 0.75
    assert same.mean == 0.75
    assert sep.mean == round(1 / 3, 4)
