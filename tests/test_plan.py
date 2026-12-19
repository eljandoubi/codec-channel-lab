import numpy as np
import pytest

from codec_channel.codecs import EncodecCodec
from codec_channel.conditions import (
    ALL_CONDITIONS,
    BIT_ERROR_CONDITIONS,
    CONDITIONS,
    CONTROL_CONDITIONS,
    INPUT_CONDITIONS,
    LOSS_CONDITIONS,
    NOT_RUN,
    PLAN,
    SAME_AS_REPEAT,
    cell_status,
    pair_seed,
)

SYSTEMS = [
    "input",
    "opus6",
    "opus12",
    "enc1.5-zero",
    "enc1.5-repeat",
    "enc1.5-interp",
    "enc1.5-ft",
    "enc1.5-ftclean",
    "enc3-zero",
    "enc3-repeat",
    "enc3-interp",
    "enc3-ft",
    "enc3-ftclean",
    "enc6-repeat",
]


def test_the_plan_lists_the_fourteen_systems_of_the_spec():
    assert list(PLAN) == SYSTEMS


def test_the_input_row_runs_on_the_nine_input_degradations_only():
    assert PLAN["input"] == (
        "clean",
        "white20",
        "white10",
        "white0",
        "babble10",
        "babble0",
        "reverb03",
        "reverb06",
        "phone",
    )


def test_the_nine_loss_conditions_are_the_iid_burst_and_noise_plus_loss_ids():
    assert LOSS_CONDITIONS == (
        "loss05",
        "loss10",
        "loss20",
        "loss30",
        "loss50",
        "burst10",
        "burst20",
        "burst20_long",
        "noise10_loss10",
    )
    assert BIT_ERROR_CONDITIONS == ("ber1e-3", "ber1e-2", "ber5e-2")


@pytest.mark.parametrize(
    ("system", "count"),
    [
        ("opus6", 21),
        ("opus12", 21),
        ("enc6-repeat", 21),
        ("enc3-repeat", 21),
        ("enc1.5-repeat", 21),
        ("enc3-ft", 21),
        ("enc1.5-ft", 21),
        ("enc3-zero", 9),
        ("enc3-interp", 9),
        ("enc1.5-zero", 9),
        ("enc1.5-interp", 9),
        ("enc3-ftclean", 13),
        ("enc1.5-ftclean", 13),
        ("input", 9),
    ],
)
def test_every_system_is_planned_on_the_number_of_conditions_of_the_brief(
    system, count
):
    assert len(PLAN[system]) == count


def test_the_plan_holds_218_system_and_condition_pairs():
    assert sum(len(v) for v in PLAN.values()) == 218


def test_the_groups_partition_the_grid_and_the_control_has_thirteen():
    groups = [INPUT_CONDITIONS, LOSS_CONDITIONS, BIT_ERROR_CONDITIONS]
    assert sum(len(g) for g in groups) == 21
    assert set().union(*groups) == set(CONDITIONS)
    assert ALL_CONDITIONS == tuple(CONDITIONS)
    assert CONTROL_CONDITIONS == ("clean", *LOSS_CONDITIONS, *BIT_ERROR_CONDITIONS)
    assert len(CONTROL_CONDITIONS) == 13
    for conditions in PLAN.values():
        assert set(conditions) <= set(CONDITIONS)
        assert len(set(conditions)) == len(conditions)


@pytest.mark.parametrize("cid", list(CONDITIONS))
def test_a_condition_is_in_the_loss_group_exactly_when_it_loses_packets(cid):
    mask = CONDITIONS[cid].loss_mask(4000, seed=1)
    assert bool(mask.any()) == (cid in LOSS_CONDITIONS)


@pytest.mark.parametrize(
    ("system", "cid", "status"),
    [
        ("enc3-zero", "loss20", "planned"),
        ("enc3-zero", "clean", SAME_AS_REPEAT),
        ("enc1.5-interp", "ber1e-2", SAME_AS_REPEAT),
        ("enc3-interp", "phone", SAME_AS_REPEAT),
        ("enc3-ftclean", "white10", NOT_RUN),
        ("enc3-ft", "white10", "planned"),
        ("input", "loss20", NOT_RUN),
        ("enc3-repeat", "phone", "planned"),
    ],
)
def test_the_status_of_a_cell_follows_the_plan(system, cid, status):
    assert cell_status(system, cid) == status


def test_the_two_status_words_are_the_ones_the_report_prints():
    assert (SAME_AS_REPEAT, NOT_RUN) == ("same as repeat", "not run")


@pytest.mark.parametrize("mode", ["zero", "interp"])
def test_the_frozen_modes_coincide_with_repeat_where_the_plan_says_so(
    encodec_model, utterance, mode
):
    repeat = EncodecCodec(encodec_model, 4, "repeat")
    other = EncodecCodec(encodec_model, 4, mode)
    speech = utterance[:16000]
    pool = [np.roll(speech, 1000 * (i + 1)) for i in range(5)]
    system = f"enc3-{mode}"
    same = [c for c in CONDITIONS if cell_status(system, c) == SAME_AS_REPEAT]
    assert len(same) == 12
    for cid in same:
        condition = CONDITIONS[cid]
        seed = pair_seed(0, "1-2-3", condition)
        a = repeat.process(speech, condition, seed, pool)
        b = other.process(speech, condition, seed, pool)
        assert np.array_equal(a, b), cid
