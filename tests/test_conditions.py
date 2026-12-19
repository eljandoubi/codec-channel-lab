import math
import pickle

import numpy as np
import pytest

from codec_channel.channel import stable_seed, substream
from codec_channel.conditions import (
    CONDITIONS,
    OUTSIDE_TRAINING_RANGE,
    Condition,
    pair_seed,
)
from codec_channel.degrade import reverb, telephone
from codec_channel.synthetic import voice_like

# ids, kinds and parameters as written in the spec
EXPECTED = {
    "clean": ("clean", {}),
    "loss05": ("iid_loss", {"p": 0.05}),
    "loss10": ("iid_loss", {"p": 0.10}),
    "loss20": ("iid_loss", {"p": 0.20}),
    "loss30": ("iid_loss", {"p": 0.30}),
    "loss50": ("iid_loss", {"p": 0.50}),
    "burst10": ("burst_loss", {"mean_loss": 0.10, "mean_burst": 4}),
    "burst20": ("burst_loss", {"mean_loss": 0.20, "mean_burst": 4}),
    "burst20_long": ("burst_loss", {"mean_loss": 0.20, "mean_burst": 10}),
    "ber1e-3": ("bit_errors", {"ber": 1e-3}),
    "ber1e-2": ("bit_errors", {"ber": 1e-2}),
    "ber5e-2": ("bit_errors", {"ber": 5e-2}),
    "white20": ("noise", {"noise": "white", "snr_db": 20}),
    "white10": ("noise", {"noise": "white", "snr_db": 10}),
    "white0": ("noise", {"noise": "white", "snr_db": 0}),
    "babble10": ("noise", {"noise": "babble", "snr_db": 10}),
    "babble0": ("noise", {"noise": "babble", "snr_db": 0}),
    "reverb03": ("reverb", {"rt60": 0.3}),
    "reverb06": ("reverb", {"rt60": 0.6}),
    "phone": ("telephone", {}),
    "noise10_loss10": ("noise_loss", {"noise": "white", "snr_db": 10, "p": 0.10}),
}


def snr_db(clean, noisy):
    return 10 * math.log10(np.mean(clean**2) / np.mean((noisy - clean) ** 2))


@pytest.fixture(scope="module")
def speech():
    return voice_like(32000, np.random.default_rng(0)).astype(np.float64)


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(1)
    return [voice_like(24000 + 4000 * i, rng) for i in range(6)]


def test_the_grid_has_the_21_ids_of_the_spec_in_that_order():
    assert len(EXPECTED) == 21
    assert list(CONDITIONS) == list(EXPECTED)


def test_every_condition_has_its_kind_and_parameters_from_the_spec():
    for cid, (kind, params) in EXPECTED.items():
        condition = CONDITIONS[cid]
        assert condition.id == cid
        assert condition.kind == kind
        assert dict(condition.params) == params


def test_three_conditions_lie_outside_the_training_range():
    assert OUTSIDE_TRAINING_RANGE == {"loss50", "burst20_long", "ber5e-2"}
    assert OUTSIDE_TRAINING_RANGE <= set(CONDITIONS)


def test_a_condition_needs_a_known_kind_and_exactly_its_parameters():
    with pytest.raises(ValueError, match="unknown condition kind"):
        Condition("x", "echo")
    with pytest.raises(ValueError, match="takes the parameters"):
        Condition("x", "iid_loss")
    with pytest.raises(ValueError, match="takes the parameters"):
        Condition("x", "iid_loss", {"p": 0.1, "q": 0.2})
    with pytest.raises(ValueError, match="takes the parameters"):
        Condition("x", "clean", {"p": 0.1})


def test_conditions_hash_pickle_and_copy_their_parameters():
    params = {"p": 0.1}
    condition = Condition("x", "iid_loss", params)
    params["p"] = 0.9
    assert condition.params["p"] == 0.1
    assert pickle.loads(pickle.dumps(condition)).params == {"p": 0.1}
    assert len({condition, Condition("x", "iid_loss", {"p": 0.1})}) == 1


@pytest.mark.parametrize(
    ("cid", "rate"), [("loss05", 0.05), ("loss30", 0.30), ("noise10_loss10", 0.10)]
)
def test_iid_conditions_lose_packets_at_their_rate(cid, rate):
    n = 200_000
    mask = CONDITIONS[cid].loss_mask(n, seed=1)
    assert mask.dtype == bool
    assert abs(mask.mean() - rate) < 4 * math.sqrt(rate * (1 - rate) / n)


@pytest.mark.parametrize(
    ("cid", "mean_loss", "mean_burst"),
    [("burst10", 0.10, 4), ("burst20", 0.20, 4), ("burst20_long", 0.20, 10)],
)
def test_burst_conditions_lose_packets_at_their_stationary_rate(
    cid, mean_loss, mean_burst
):
    n = 400_000
    mask = CONDITIONS[cid].loss_mask(n, seed=2)
    q = 1 / mean_burst
    rho = 1 - q - q * mean_loss / (1 - mean_loss)
    sigma = math.sqrt(mean_loss * (1 - mean_loss) / n * (1 + rho) / (1 - rho))
    assert abs(mask.mean() - mean_loss) < 4 * sigma


@pytest.mark.parametrize("cid", ["clean", "ber1e-2", "white10", "reverb03", "phone"])
def test_conditions_without_packet_loss_never_lose_a_packet(cid):
    mask = CONDITIONS[cid].loss_mask(500, seed=3)
    assert mask.shape == (500,)
    assert not mask.any()


@pytest.mark.parametrize(
    ("cid", "ber"), [("ber1e-3", 1e-3), ("ber1e-2", 1e-2), ("ber5e-2", 5e-2)]
)
def test_bit_error_conditions_flip_tokens_and_packets_at_their_rate(cid, ber):
    condition = CONDITIONS[cid]
    assert condition.ber == ber
    n, bits = 100_000, 10
    flipped = condition.flip_tokens(np.zeros(n, dtype=np.int64), bits, seed=4)
    ones = sum(int(((flipped >> b) & 1).sum()) for b in range(bits))
    assert abs(ones / (n * bits) - ber) < 4 * math.sqrt(ber * (1 - ber) / (n * bits))
    packets = condition.flip_packets([bytes(500)] * 100, seed=4)
    assert len(set(packets)) > 1
    ones = int(np.unpackbits(np.frombuffer(b"".join(packets), dtype=np.uint8)).sum())
    assert abs(ones / (8 * 500 * 100) - ber) < 4 * math.sqrt(ber * (1 - ber) / 400_000)


@pytest.mark.parametrize("cid", ["clean", "loss20", "burst10", "white10", "phone"])
def test_conditions_without_bit_errors_leave_tokens_and_packets_alone(cid):
    condition = CONDITIONS[cid]
    assert condition.ber == 0.0
    tokens = np.arange(300, dtype=np.int64) % 1024
    assert np.array_equal(condition.flip_tokens(tokens, 10, seed=5), tokens)
    assert condition.flip_packets([b"abc", b"de"], seed=5) == [b"abc", b"de"]


@pytest.mark.parametrize(
    ("cid", "target"),
    [("white20", 20), ("white10", 10), ("white0", 0), ("babble10", 10), ("babble0", 0)],
)
def test_noise_conditions_reach_their_snr(cid, target, speech, pool):
    out = CONDITIONS[cid].degrade_input(speech, seed=6, pool=pool)
    assert abs(snr_db(speech, out) - target) < 1e-6


def test_the_noise_and_loss_condition_adds_10_db_noise(speech):
    out = CONDITIONS["noise10_loss10"].degrade_input(speech, seed=7)
    assert abs(snr_db(speech, out) - 10) < 1e-6


def test_reverb_and_phone_apply_the_degradations_of_the_same_names(speech):
    seed = 8
    out = CONDITIONS["reverb06"].degrade_input(speech, seed)
    assert np.array_equal(out, reverb(speech, 0.6, substream(seed, "input")))
    assert np.array_equal(
        CONDITIONS["phone"].degrade_input(speech, seed), telephone(speech)
    )


@pytest.mark.parametrize("cid", ["clean", "loss10", "burst20", "ber1e-2"])
def test_conditions_that_do_not_touch_the_input_return_it_unchanged(cid, speech):
    assert np.array_equal(CONDITIONS[cid].degrade_input(speech, seed=9), speech)


@pytest.mark.parametrize("cid", list(CONDITIONS))
def test_the_degraded_input_is_always_a_new_array_of_the_same_length(cid, speech, pool):
    out = CONDITIONS[cid].degrade_input(speech, seed=10, pool=pool)
    assert out.shape == speech.shape
    assert out is not speech
    assert not np.shares_memory(out, speech)


def test_the_pair_seed_is_the_hash_of_base_seed_utterance_and_condition_ids():
    condition = CONDITIONS["loss10"]
    expected = stable_seed(7, "1089-134686-0000", "loss10")
    assert pair_seed(7, "1089-134686-0000", condition) == expected


def test_every_system_gets_the_same_loss_pattern_whatever_else_it_draws(speech):
    condition = CONDITIONS["noise10_loss10"]
    seed = pair_seed(0, "1089-134686-0000", condition)
    first_system = condition.loss_mask(300, seed)
    condition.degrade_input(speech, seed)
    condition.flip_tokens(np.zeros(500, dtype=np.int64), 10, seed)
    second_system = condition.loss_mask(300, seed)
    assert np.array_equal(first_system, second_system)
    assert first_system.any()


def test_patterns_differ_across_utterances_and_across_conditions():
    loss10, loss20 = CONDITIONS["loss10"], CONDITIONS["loss20"]
    a = loss10.loss_mask(400, pair_seed(0, "1089-134686-0000", loss10))
    b = loss10.loss_mask(400, pair_seed(0, "1089-134686-0001", loss10))
    c = loss20.loss_mask(400, pair_seed(0, "1089-134686-0000", loss20))
    d = loss10.loss_mask(400, pair_seed(1, "1089-134686-0000", loss10))
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, d)
    assert c.sum() > a.sum()


def test_the_loss_and_bit_error_kind_needs_both_parameters():
    Condition("x", "loss_ber", {"p": 0.1, "ber": 0.01})
    with pytest.raises(ValueError, match="takes the parameters"):
        Condition("x", "loss_ber", {"p": 0.1})


def test_the_loss_and_bit_error_kind_acts_like_its_two_parts_on_one_seed():
    both = Condition("x", "loss_ber", {"p": 0.2, "ber": 0.01})
    loss, errors = CONDITIONS["loss20"], CONDITIONS["ber1e-2"]
    tokens = np.arange(600, dtype=np.int64) % 1024
    assert both.ber == 0.01
    assert np.array_equal(both.loss_mask(300, 3), loss.loss_mask(300, 3))
    assert np.array_equal(
        both.flip_tokens(tokens, 10, 3), errors.flip_tokens(tokens, 10, 3)
    )
    assert np.array_equal(both.degrade_input(np.ones(5), 3), np.ones(5))
