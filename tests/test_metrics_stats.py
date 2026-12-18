import math

import numpy as np
import pytest

from codec_channel.metrics import (
    UndefinedMetricWarning,
    alignment_lag,
    group_bootstrap_mean,
    group_replicates,
    paired_bootstrap,
    si_sdr,
)

REF = np.array([1.0, -1.0, 1.0, -1.0])
ORTHOGONAL = np.array([1.0, 1.0, -1.0, -1.0])


def test_si_sdr_of_a_signal_with_orthogonal_noise_at_a_quarter_of_its_power():
    # target energy 4, noise 0.5 * ORTHOGONAL has energy 1: 10 log10(4) dB
    deg = REF + 0.5 * ORTHOGONAL
    assert si_sdr(REF, deg) == pytest.approx(10 * math.log10(4), abs=1e-12)


def test_si_sdr_ignores_the_scale_and_the_offset_of_the_estimate():
    deg = REF + 0.5 * ORTHOGONAL
    assert si_sdr(REF, 3.0 * deg) == pytest.approx(10 * math.log10(4), abs=1e-12)
    assert si_sdr(REF, deg + 5.0) == pytest.approx(10 * math.log10(4), abs=1e-12)


def test_si_sdr_goes_negative_when_the_noise_outweighs_the_target():
    # alpha = 0.5, target energy 1, noise ORTHOGONAL energy 4: 10 log10(1/4) dB
    deg = 0.5 * REF + ORTHOGONAL
    assert si_sdr(REF, deg) == pytest.approx(-10 * math.log10(4), abs=1e-12)


def test_si_sdr_is_infinite_for_a_scaled_copy_and_minus_infinite_when_orthogonal():
    assert si_sdr(REF, 2 * REF) == math.inf
    assert si_sdr(REF, ORTHOGONAL) == -math.inf


def test_si_sdr_of_silence_is_nan_with_the_reason():
    with pytest.warns(UndefinedMetricWarning, match="reference is silent"):
        assert math.isnan(si_sdr(np.zeros(4), REF))
    with pytest.warns(UndefinedMetricWarning, match="degraded signal is silent"):
        assert math.isnan(si_sdr(REF, np.zeros(4)))
    with pytest.warns(UndefinedMetricWarning, match="reference is silent"):
        assert math.isnan(si_sdr(np.full(4, 0.3), REF))


def test_si_sdr_rejects_signals_of_different_lengths():
    with pytest.raises(ValueError, match="shapes differ"):
        si_sdr(REF, REF[:3])


def test_identical_inputs_give_a_zero_interval():
    a = np.random.default_rng(0).standard_normal(40)
    groups = np.repeat(np.arange(10), 4)
    result = paired_bootstrap(a, a, groups)
    assert (result.mean, result.low, result.high) == (0.0, 0.0, 0.0)
    assert result.n_groups == 10
    assert result.n_items == 40


def test_a_shifted_copy_gives_a_positive_interval_around_the_shift():
    b = np.random.default_rng(1).standard_normal(60)
    # groups of 3 items shifted by 0.4, 0.5 or 0.6: the mean shift is 0.5
    shift = 0.5 + 0.1 * ((np.arange(60) // 3) % 3 - 1)
    groups = np.repeat(np.arange(20), 3)
    result = paired_bootstrap(b + shift, b, groups)
    assert result.mean == pytest.approx(shift.mean())
    assert 0.4 < result.low < result.mean < result.high < 0.6


def test_whole_groups_are_resampled_and_weighted_by_their_size():
    # group A: 3 items of +1, group B: 1 item of -1; a draw of two groups gives
    # (3+3)/6 = 1, (3-1)/4 = 0.5 or (-1-1)/2 = -1, and nothing else
    values = np.array([1.0, 1.0, 1.0, -1.0])
    groups = np.array(["A", "A", "A", "B"])
    replicates = group_replicates(values, groups, 4000, seed=0)
    assert set(np.unique(replicates)) == {1.0, 0.5, -1.0}
    for value, share in ((1.0, 0.25), (0.5, 0.5), (-1.0, 0.25)):
        sigma = math.sqrt(share * (1 - share) / 4000)
        assert abs(np.mean(replicates == value) - share) < 4 * sigma
    result = group_bootstrap_mean(values, groups, n_boot=4000, seed=0)
    assert (result.mean, result.low, result.high) == (0.5, -1.0, 1.0)
    assert (result.n_groups, result.n_items) == (2, 4)


def test_the_result_does_not_depend_on_the_order_of_the_items():
    rng = np.random.default_rng(2)
    values = rng.standard_normal(30)
    groups = np.repeat(np.arange(10), 3)
    order = rng.permutation(30)
    a = group_bootstrap_mean(values, groups, seed=5)
    b = group_bootstrap_mean(values[order], groups[order], seed=5)
    for name in ("mean", "low", "high"):
        assert getattr(a, name) == pytest.approx(getattr(b, name), abs=1e-12)
    assert (a.n_groups, a.n_items) == (b.n_groups, b.n_items)


def test_the_seed_fixes_the_interval():
    values = np.random.default_rng(3).standard_normal(30)
    groups = np.repeat(np.arange(10), 3)
    assert group_bootstrap_mean(values, groups, seed=1) == group_bootstrap_mean(
        values, groups, seed=1
    )
    other = group_bootstrap_mean(values, groups, seed=2)
    assert other != group_bootstrap_mean(values, groups, seed=1)


def test_the_interval_of_a_mean_brackets_it():
    values = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    groups = np.array([0, 0, 1, 1, 2, 2])
    result = group_bootstrap_mean(values, groups, n_boot=5000, seed=0)
    assert result.mean == 2.0
    assert 1.0 <= result.low < 2.0 < result.high <= 3.0


def test_pairs_with_nan_are_dropped_and_counted_out():
    a = np.array([2.0, 3.0, np.nan, 5.0, 6.0, 7.0])
    b = np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0])
    groups = np.array(["x", "x", "y", "y", "z", "z"])
    result = paired_bootstrap(a, b, groups)
    # kept differences: 1, 2, 5, 6 in groups x, x, z, z
    assert result.mean == pytest.approx(3.5)
    assert (result.n_groups, result.n_items) == (2, 4)


def test_nothing_left_after_dropping_nan_gives_nan_without_an_error():
    result = paired_bootstrap(np.array([np.nan]), np.array([1.0]), np.array([0]))
    assert math.isnan(result.mean)
    assert math.isnan(result.low)
    assert (result.n_groups, result.n_items) == (0, 0)


def test_lengths_must_agree():
    with pytest.raises(ValueError, match="cannot be paired"):
        paired_bootstrap(np.zeros(3), np.zeros(4), np.zeros(3))
    with pytest.raises(ValueError, match="group labels"):
        group_bootstrap_mean(np.zeros(3), np.zeros(4))


def test_the_lag_is_the_delay_of_the_degraded_signal_after_the_reference():
    x = np.random.default_rng(0).standard_normal(2000)
    delayed = np.concatenate([np.zeros(5), x[:-5]])
    advanced = np.concatenate([x[3:], np.zeros(3)])
    assert alignment_lag(x, delayed) == 5
    assert alignment_lag(x, advanced) == -3
    assert alignment_lag(x, 0.5 * delayed) == 5
    assert alignment_lag(x, x) == 0


def test_the_lag_needs_signals_of_one_length_and_neither_silent():
    x = np.random.default_rng(1).standard_normal(100)
    with pytest.raises(ValueError, match="shapes differ"):
        alignment_lag(x, x[:-1])
    with pytest.raises(ValueError, match="silent"):
        alignment_lag(x, np.zeros(100))
    with pytest.raises(ValueError, match="silent"):
        alignment_lag(np.zeros(100), x)
