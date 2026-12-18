import numpy as np
import pytest

from codec_channel.codecs import EncodecCodec, InputOnly, OpusCodec
from codec_channel.conditions import CONDITIONS
from codec_channel.synthetic import voice_like
from fake_opus import make_fake_lib


@pytest.fixture(scope="module")
def pool():
    return [
        voice_like(16000 + 2000 * i, np.random.default_rng(50 + i)) for i in range(6)
    ]


@pytest.mark.parametrize("n", [15999, 16001])
@pytest.mark.parametrize("cid", list(CONDITIONS))
def test_every_codec_returns_the_input_length_under_every_condition(
    cid, n, encodec_model, pool
):
    x = voice_like(n, np.random.default_rng(n))
    codecs = [
        EncodecCodec(encodec_model, 2, "interp"),
        EncodecCodec(encodec_model, 8, "zero"),
        InputOnly(),
        OpusCodec(12000, lib=make_fake_lib()),
    ]
    for codec in codecs:
        out = codec.process(x, CONDITIONS[cid], 3, pool)
        assert out.shape == (n,), codec.name
        assert out.dtype == np.float32, codec.name
        assert np.isfinite(out).all(), codec.name
