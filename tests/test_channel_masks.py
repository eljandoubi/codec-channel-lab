import math

import numpy as np
import pytest

from codec_channel.channel import (
    gilbert_elliott_mask,
    iid_loss_mask,
    n_packets,
    stable_seed,
    substream,
)


def run_lengths(mask):
    """Lengths of the runs of True in a boolean mask."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def test_stable_seed_is_the_leading_bytes_of_a_sha256():
    # sha256 of [7,"1089-134686-0000","loss10"] taken from shasum -a 256
    expected = int("c7c3b060570ca4fd", 16)
    assert stable_seed(7, "1089-134686-0000", "loss10") == expected


def test_stable_seed_changes_with_every_part_and_with_its_type():
    base = stable_seed(7, "1089-134686-0000", "loss10")
    others = [
        stable_seed(8, "1089-134686-0000", "loss10"),
        stable_seed(7, "1089-134686-0001", "loss10"),
        stable_seed(7, "1089-134686-0000", "loss20"),
        stable_seed(7, "1089-134686-0000"),
        stable_seed("7", "1089-134686-0000", "loss10"),
    ]
    assert len({base, *others}) == 6


def test_substreams_repeat_and_do_not_disturb_each_other():
    first = substream(5, "loss").random(4)
    substream(5, "noise").random(100)
    again = substream(5, "loss").random(4)
    other = substream(5, "bits").random(4)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize(
    ("samples", "packets"),
    [(0, 0), (1, 1), (640, 1), (641, 2), (16000, 25), (16001, 26)],
)
def test_packet_count_is_samples_over_640_rounded_up(samples, packets):
    assert n_packets(samples) == packets


def test_iid_mask_rate_is_within_four_binomial_deviations():
    n, p = 200_000, 0.1
    mask = iid_loss_mask(n, p, np.random.default_rng(0))
    sigma = math.sqrt(p * (1 - p) / n)
    assert mask.dtype == bool
    assert mask.shape == (n,)
    assert abs(mask.mean() - p) < 4 * sigma


def test_iid_mask_extremes_and_validation():
    rng = np.random.default_rng(0)
    assert not iid_loss_mask(50, 0.0, rng).any()
    assert iid_loss_mask(50, 1.0, rng).all()
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="outside"):
            iid_loss_mask(5, bad, rng)


@pytest.mark.parametrize(("mean_loss", "mean_burst"), [(0.1, 4), (0.2, 4), (0.2, 10)])
def test_gilbert_elliott_loss_and_burst_length_match_their_targets(
    mean_loss, mean_burst
):
    n = 400_000
    mask = gilbert_elliott_mask(n, mean_loss, mean_burst, np.random.default_rng(1))
    q = 1 / mean_burst
    r = q * mean_loss / (1 - mean_loss)
    rho = 1 - q - r
    # two-state chain: variance of the mean inflated by (1 + rho) / (1 - rho)
    sigma_loss = math.sqrt(mean_loss * (1 - mean_loss) / n * (1 + rho) / (1 - rho))
    assert abs(mask.mean() - mean_loss) < 4 * sigma_loss
    runs = run_lengths(mask)
    # run lengths are geometric with success probability q
    sigma_run = math.sqrt((1 - q) / q**2 / len(runs))
    assert abs(runs.mean() - mean_burst) < 4 * sigma_run


def test_gilbert_elliott_first_packet_follows_the_stationary_loss():
    rng = np.random.default_rng(2)
    n_masks, mean_loss = 20_000, 0.2
    first = [gilbert_elliott_mask(1, mean_loss, 4, rng)[0] for _ in range(n_masks)]
    sigma = math.sqrt(mean_loss * (1 - mean_loss) / n_masks)
    assert abs(np.mean(first) - mean_loss) < 4 * sigma


def test_gilbert_elliott_without_loss_never_loses_and_is_repeatable():
    assert not gilbert_elliott_mask(100, 0.0, 4, np.random.default_rng(0)).any()
    a = gilbert_elliott_mask(500, 0.2, 4, np.random.default_rng(3))
    b = gilbert_elliott_mask(500, 0.2, 4, np.random.default_rng(3))
    c = gilbert_elliott_mask(500, 0.2, 4, np.random.default_rng(4))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize(
    ("mean_loss", "mean_burst", "message"),
    [(1.0, 4, "outside"), (0.9, 2, "too high"), (0.2, 0.5, "below one")],
)
def test_gilbert_elliott_rejects_impossible_settings(mean_loss, mean_burst, message):
    with pytest.raises(ValueError, match=message):
        gilbert_elliott_mask(10, mean_loss, mean_burst, np.random.default_rng(0))
