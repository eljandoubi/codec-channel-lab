import math

import numpy as np
import pytest

from codec_channel.channel import flip_bits, flip_bytes


def flipped_bit_fraction(before, after, bits):
    """Fraction of the bits that differ, over all tokens."""
    changed = before ^ after
    return float(np.mean([((changed >> b) & 1).mean() for b in range(bits)]))


def test_ber_one_flips_every_bit_so_a_token_becomes_its_complement():
    # hand calculation: 1023 - t for 10 bits
    tokens = np.array([[0, 1, 5, 1023]], dtype=np.int64)
    out = flip_bits(tokens, 10, 1.0, np.random.default_rng(0))
    assert out.tolist() == [[1023, 1022, 1018, 0]]


def test_ber_zero_changes_nothing_and_the_input_is_never_modified():
    tokens = np.arange(100, dtype=np.int64) % 1024
    before = tokens.copy()
    assert np.array_equal(flip_bits(tokens, 10, 0.0, np.random.default_rng(0)), tokens)
    flip_bits(tokens, 10, 1.0, np.random.default_rng(0))
    assert np.array_equal(tokens, before)


def test_flipped_tokens_stay_below_two_to_the_bits_and_keep_dtype_and_shape():
    tokens = np.random.default_rng(1).integers(0, 1024, size=(3, 4, 50))
    out = flip_bits(tokens, 10, 0.3, np.random.default_rng(2))
    assert out.shape == tokens.shape
    assert out.dtype == tokens.dtype
    assert out.min() >= 0
    assert out.max() < 1024


def test_flip_rate_is_the_requested_one_overall_and_for_every_bit_position():
    n, bits, ber = 100_000, 10, 0.01
    tokens = np.random.default_rng(3).integers(0, 2**bits, size=n)
    out = flip_bits(tokens, bits, ber, np.random.default_rng(4))
    sigma = math.sqrt(ber * (1 - ber) / (n * bits))
    assert abs(flipped_bit_fraction(tokens, out, bits) - ber) < 4 * sigma
    sigma_bit = math.sqrt(ber * (1 - ber) / n)
    for b in range(bits):
        rate = (((tokens ^ out) >> b) & 1).mean()
        assert abs(rate - ber) < 4 * sigma_bit


def test_every_codebook_is_hit_equally():
    tokens = np.zeros((4, 8, 3000), dtype=np.int64)
    out = flip_bits(tokens, 10, 0.02, np.random.default_rng(5))
    sigma = math.sqrt(0.02 * 0.98 / (4 * 3000 * 10))
    for q in range(8):
        rate = flipped_bit_fraction(tokens[:, q], out[:, q], 10)
        assert abs(rate - 0.02) < 4 * sigma


def test_the_same_generator_state_gives_the_same_flips():
    tokens = np.arange(200, dtype=np.int64)
    a = flip_bits(tokens, 10, 0.2, np.random.default_rng(6))
    b = flip_bits(tokens, 10, 0.2, np.random.default_rng(6))
    c = flip_bits(tokens, 10, 0.2, np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize(
    ("tokens", "ber", "message"),
    [
        (np.array([1024]), 0.1, "outside"),
        (np.array([-1]), 0.1, "outside"),
        (np.array([1.5]), 0.1, "integers"),
        (np.array([1]), 1.5, "bit error rate"),
    ],
)
def test_bad_tokens_or_rates_are_rejected(tokens, ber, message):
    with pytest.raises(ValueError, match=message):
        flip_bits(tokens, 10, ber, np.random.default_rng(0))


def test_bytes_ber_one_flips_every_bit_and_ber_zero_keeps_the_packet():
    packet = bytes([0x00, 0x0F, 0xA5, 0xFF])
    rng = np.random.default_rng(0)
    assert flip_bytes(packet, 1.0, rng) == bytes([0xFF, 0xF0, 0x5A, 0x00])
    assert flip_bytes(packet, 0.0, rng) == packet
    assert flip_bytes(b"", 0.5, rng) == b""


def test_byte_flip_rate_is_binomial_and_the_header_byte_is_not_spared():
    rng = np.random.default_rng(1)
    packet = bytes(100_000)
    out = np.frombuffer(flip_bytes(packet, 0.05, rng), dtype=np.uint8)
    assert len(out) == len(packet)
    n_bits = 8 * len(packet)
    flipped = int(np.unpackbits(out).sum())
    assert abs(flipped / n_bits - 0.05) < 4 * math.sqrt(0.05 * 0.95 / n_bits)
    # a byte survives with probability 0.75 ** 8 at ber 0.25: the first byte included
    trials = 4000
    altered = sum(flip_bytes(bytes(2), 0.25, rng)[0] != 0 for _ in range(trials))
    expected = 1 - 0.75**8
    assert abs(altered / trials - expected) < 4 * math.sqrt(
        expected * (1 - expected) / trials
    )
