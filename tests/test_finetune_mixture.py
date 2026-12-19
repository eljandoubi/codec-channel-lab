import math

import numpy as np
import pytest
import torch

from codec_channel.channel import n_packets
from codec_channel.codecs import EncodecCodec
from codec_channel.conditions import Condition
from codec_channel.finetune import (
    CLEAN,
    COMPONENTS,
    damaged_embeddings,
    draw_condition,
    learning_rate,
    mixture_spec,
    training_damage,
)
from codec_channel.synthetic import voice_like


def binomial_tolerance(p, n):
    return 4 * math.sqrt(p * (1 - p) / n)


@pytest.fixture(scope="module")
def draws():
    rng = np.random.default_rng(0)
    return [draw_condition(rng) for _ in range(40_000)]


def test_the_mixture_has_the_weights_and_ranges_of_the_spec():
    spec = {c.kind: (c.weight, c.ranges) for c in COMPONENTS}
    assert spec == {
        "clean": (0.20, {}),
        "iid_loss": (0.25, {"p": (0.05, 0.40, "uniform")}),
        "burst_loss": (
            0.25,
            {"mean_loss": (0.05, 0.35, "uniform"), "mean_burst": (2, 6, "uniform")},
        ),
        "bit_errors": (0.20, {"ber": (1e-3, 3e-2, "log")}),
        "loss_ber": (
            0.10,
            {"p": (0.05, 0.30, "uniform"), "ber": (1e-3, 1e-2, "log")},
        ),
    }
    assert sum(c.weight for c in COMPONENTS) == pytest.approx(1.0)
    assert [row["kind"] for row in mixture_spec()] == list(spec)


def test_kinds_are_drawn_with_the_mixture_weights(draws):
    for component in COMPONENTS:
        share = sum(c.kind == component.kind for c in draws) / len(draws)
        assert abs(share - component.weight) < binomial_tolerance(
            component.weight, len(draws)
        )


def test_loss_rates_are_uniform_between_their_bounds(draws):
    rates = np.array([c.params["p"] for c in draws if c.kind == "iid_loss"])
    assert rates.min() >= 0.05 and rates.max() <= 0.40
    spread = (0.40 - 0.05) / math.sqrt(12) / math.sqrt(len(rates))
    assert abs(rates.mean() - 0.225) < 4 * spread
    assert rates.min() < 0.06 and rates.max() > 0.39


def test_burst_conditions_draw_loss_and_burst_length_in_their_ranges(draws):
    bursts = [c for c in draws if c.kind == "burst_loss"]
    loss = np.array([c.params["mean_loss"] for c in bursts])
    length = np.array([c.params["mean_burst"] for c in bursts])
    assert 0.05 <= loss.min() and loss.max() <= 0.35
    assert 2.0 <= length.min() and length.max() <= 6.0
    assert abs(loss.mean() - 0.20) < 4 * 0.30 / math.sqrt(12 * len(bursts))
    assert abs(length.mean() - 4.0) < 4 * 4.0 / math.sqrt(12 * len(bursts))


def test_bit_error_rates_are_log_uniform_between_their_bounds(draws):
    rates = np.array([c.params["ber"] for c in draws if c.kind == "bit_errors"])
    assert rates.min() >= 1e-3 and rates.max() <= 3e-2
    low, high = math.log10(1e-3), math.log10(3e-2)
    spread = (high - low) / math.sqrt(12) / math.sqrt(len(rates))
    assert abs(np.log10(rates).mean() - (low + high) / 2) < 4 * spread


def test_loss_and_bit_error_samples_carry_both_parameters_in_their_ranges(draws):
    both = [c for c in draws if c.kind == "loss_ber"]
    p = np.array([c.params["p"] for c in both])
    ber = np.array([c.params["ber"] for c in both])
    assert p.min() >= 0.05 and p.max() <= 0.30
    assert ber.min() >= 1e-3 and ber.max() <= 1e-2


def test_every_draw_is_a_valid_condition_with_a_readable_label(draws):
    assert all(isinstance(c, Condition) for c in draws)
    assert next(c for c in draws if c.kind == "clean").id == "clean()"
    assert next(c for c in draws if c.kind == "iid_loss").id.startswith("iid_loss(p=")


def test_the_conditions_of_a_step_depend_on_seed_step_and_position_only():
    a, seeds_a = training_damage("mixture", 0, 5, 16)
    b, seeds_b = training_damage("mixture", 0, 5, 16)
    small, seeds_small = training_damage("mixture", 0, 5, 4)
    other_step, _ = training_damage("mixture", 0, 6, 16)
    other_seed, _ = training_damage("mixture", 1, 5, 16)
    assert a == b and seeds_a == seeds_b
    assert a[:4] == small and seeds_a[:4] == seeds_small
    assert a != other_step and a != other_seed
    assert len(set(seeds_a)) == 16
    assert [dict(c.params) for c in a] == [dict(c.params) for c in b]


def test_the_control_uses_the_same_seeds_with_clean_streams_only():
    conditions, seeds = training_damage("none", 0, 5, 16)
    assert conditions == [CLEAN] * 16
    assert seeds == training_damage("mixture", 0, 5, 16)[1]
    with pytest.raises(ValueError, match="mixture or none"):
        training_damage("noise", 0, 0, 2)


@pytest.fixture(scope="module")
def stream(encodec_model):
    rng = np.random.default_rng(3)
    wav = np.stack([voice_like(24000, rng, 24000) for _ in range(2)])
    codec = EncodecCodec(encodec_model, 4)
    with torch.no_grad():
        codes, _ = codec.encode(torch.from_numpy(wav)[:, None])
        emb = encodec_model.quantizer.decode(codes.transpose(0, 1))
    return codes, emb


def test_a_clean_sample_keeps_its_embedding_and_a_fully_lost_one_is_zero(
    encodec_model, stream
):
    codes, emb = stream
    lost_all = Condition("all", "iid_loss", {"p": 1.0})
    with torch.no_grad():
        out = damaged_embeddings(encodec_model, codes, [CLEAN, lost_all], [0, 1], 16000)
    assert out.shape == emb.shape
    assert torch.equal(out[0], emb[0])
    assert not out[1].any()


def test_certain_bit_errors_complement_every_token(encodec_model, stream):
    codes, _ = stream
    flipped = Condition("flip", "bit_errors", {"ber": 1.0})
    with torch.no_grad():
        out = damaged_embeddings(encodec_model, codes, [flipped] * 2, [0, 1], 16000)
        # every 10-bit token t becomes 1023 - t
        expected = encodec_model.quantizer.decode((1023 - codes).transpose(0, 1))
    assert torch.equal(out, expected)


def test_a_lost_packet_zeroes_exactly_its_three_frames(encodec_model, stream):
    codes, emb = stream
    condition = Condition("half", "iid_loss", {"p": 0.5})
    seed = 11
    packets = condition.loss_mask(n_packets(16000), seed)
    zeroed = np.repeat(packets, 3)[:75]
    with torch.no_grad():
        out = damaged_embeddings(encodec_model, codes[:1], [condition], [seed], 16000)
    assert 0 < zeroed.sum() < 75
    assert not out[0][:, torch.from_numpy(zeroed)].any()
    assert torch.equal(out[0][:, torch.from_numpy(~zeroed)], emb[0][:, ~zeroed])


def test_each_sample_of_a_batch_gets_its_own_condition_and_seed(encodec_model, stream):
    codes, _ = stream
    condition = Condition("half", "iid_loss", {"p": 0.5})
    with torch.no_grad():
        both = damaged_embeddings(
            encodec_model, codes, [condition, condition], [1, 2], 16000
        )
        first = damaged_embeddings(encodec_model, codes[:1], [condition], [1], 16000)
        second = damaged_embeddings(encodec_model, codes[1:], [condition], [2], 16000)
    assert torch.equal(both[:1], first)
    assert torch.equal(both[1:], second)


def test_the_learning_rate_warms_up_then_decays_by_a_cosine_to_a_floor():
    args = {"base": 1e-3, "warmup": 4, "total": 14, "final_fraction": 0.1}
    assert learning_rate(0, **args) == pytest.approx(2.5e-4)
    assert learning_rate(3, **args) == pytest.approx(1e-3)
    assert learning_rate(4, **args) == pytest.approx(1e-3)
    # halfway through the decay: cos(pi / 2) = 0, so 0.1 + 0.9 * 0.5 of the base
    assert learning_rate(9, **args) == pytest.approx(5.5e-4)
    assert learning_rate(14, **args) == pytest.approx(1e-4)
    rates = [learning_rate(s, **args) for s in range(4, 15)]
    assert all(a >= b for a, b in zip(rates, rates[1:], strict=False))


def test_without_warm_up_the_first_step_runs_at_the_base_rate():
    assert learning_rate(0, 1e-3, 0, 10, 0.1) == pytest.approx(1e-3)
