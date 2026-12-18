import sys
from types import SimpleNamespace

import numpy as np
import pytest

from codec_channel import codecs
from codec_channel.channel import n_packets
from codec_channel.codecs import (
    OpusCodec,
    OpusUnavailable,
    decode_or_conceal,
    load_opuslib,
)
from codec_channel.conditions import CONDITIONS, Condition
from codec_channel.metrics import alignment_lag
from codec_channel.synthetic import voice_like

LOOKAHEAD = 104
HEADER = 0x7A
MARKER = 1000
PACKET_BYTES = 1 + 2 * 640
LOSS30 = CONDITIONS["loss30"]


class FakeOpusError(Exception):
    pass


def make_fake_lib(reported_lookahead=LOOKAHEAD):
    """A lossless stand-in for opuslib whose decoder delays the audio by LOOKAHEAD."""
    # a packet is a header byte and the PCM samples; an empty packet decodes to a
    # block of MARKER and a packet with another header is refused
    log = SimpleNamespace(encoders=[], decoders=[])

    class Encoder:
        lookahead = reported_lookahead
        inband_fec = 0

        def __init__(self, fs, channels, application):
            self.fs, self.channels, self.application = fs, channels, application
            self.bitrate = self.vbr = self.complexity = None
            log.encoders.append(self)

        def encode(self, pcm, frame_size):
            assert len(pcm) == 2 * frame_size
            return bytes([HEADER]) + pcm

    class Decoder:
        def __init__(self, fs, channels):
            self.fs, self.channels = fs, channels
            self.tail = np.zeros(LOOKAHEAD, dtype=np.int16)
            self.calls = []
            log.decoders.append(self)

        def decode(self, data, frame_size):
            self.calls.append(len(data))
            if len(data) == 0:
                pcm = np.full(frame_size, MARKER, dtype=np.int16)
            elif data[0] != HEADER:
                raise FakeOpusError("invalid packet")
            else:
                pcm = np.frombuffer(data[1:], dtype=np.int16)
            joined = np.concatenate([self.tail, pcm])
            self.tail = joined[frame_size:]
            return joined[:frame_size].tobytes()

    lib = SimpleNamespace(
        Encoder=Encoder,
        Decoder=Decoder,
        OpusError=FakeOpusError,
        APPLICATION_VOIP=2048,
        log=log,
    )
    return lib


def quantised(x):
    """The input as the codec sees it: rounded to 16 bits."""
    return np.round(x.astype(np.float64) * 32768) / 32768


@pytest.fixture()
def fake():
    return make_fake_lib()


def test_a_lossless_codec_with_a_delay_comes_back_aligned_and_the_same_length(fake):
    codec = OpusCodec(6000, lib=fake)
    for n in (16000, 16001, 15999, 640, 641, 639, 5000):
        x = voice_like(n, np.random.default_rng(n))
        out = codec.process(x, CONDITIONS["clean"], 0)
        assert out.shape == (n,)
        # with the delay of 104 samples removed, sample i out is sample i in
        assert np.allclose(out, quantised(x), atol=1e-9)
        assert alignment_lag(x, out) == 0


def test_a_lookahead_that_is_not_removed_shows_up_as_a_lag_of_the_delay():
    wrong = make_fake_lib(reported_lookahead=0)
    x = voice_like(16000, np.random.default_rng(6))
    out = OpusCodec(6000, lib=wrong).process(x, CONDITIONS["clean"], 0)
    assert alignment_lag(x, out) == LOOKAHEAD


def test_the_encoder_is_mono_16k_voip_constant_bitrate_complexity_10(fake):
    OpusCodec(12000, lib=fake).process(
        voice_like(3000, np.random.default_rng(0)), CONDITIONS["clean"], 0
    )
    (encoder,) = fake.log.encoders
    assert (encoder.fs, encoder.channels) == (16000, 1)
    assert encoder.application == fake.APPLICATION_VOIP
    assert (encoder.bitrate, encoder.vbr, encoder.complexity) == (12000, 0, 10)
    (decoder,) = fake.log.decoders
    assert (decoder.fs, decoder.channels) == (16000, 1)


def test_the_codec_reports_its_settings_as_read_back_from_the_encoder(fake):
    codec = OpusCodec(6000, lib=fake)
    assert codec.settings() == {
        "bitrate_bps": 6000,
        "vbr": 0,
        "complexity": 10,
        "inband_fec": 0,
        "lookahead": LOOKAHEAD,
        "frame_samples": 640,
    }


@pytest.mark.parametrize(
    ("bps", "name", "kbps"), [(6000, "opus6", 6.0), (12000, "opus12", 12.0)]
)
def test_names_and_nominal_bitrates(fake, bps, name, kbps):
    codec = OpusCodec(bps, lib=fake)
    assert (codec.name, codec.bitrate_kbps) == (name, kbps)


def test_lost_packets_are_decoded_from_an_empty_packet_and_nothing_else(fake):
    x = voice_like(2 * 16000, np.random.default_rng(1))
    seed = 5
    result = OpusCodec(6000, lib=fake).process_full(x, LOSS30, seed)
    total = n_packets(len(x) + LOOKAHEAD)
    expected_lost = LOSS30.loss_mask(total, seed)
    assert expected_lost.any()
    (decoder,) = fake.log.decoders
    assert decoder.calls == [0 if lost else PACKET_BYTES for lost in expected_lost]
    assert (result.n_packets, result.n_lost) == (total, expected_lost.sum())
    reference = quantised(x)
    for k in range(n_packets(len(x))):
        segment = slice(640 * k, min(640 * (k + 1), len(x)))
        if expected_lost[k]:
            assert np.allclose(result.wav[segment], MARKER / 32768)
        else:
            assert np.allclose(result.wav[segment], reference[segment], atol=1e-9)


def test_the_shared_packets_of_the_loss_pattern_are_those_encodec_uses():
    # the extra packet that holds the codec delay comes after the shared ones
    for condition in (CONDITIONS["loss30"], CONDITIONS["burst20"]):
        for n in (16000, 15900, 640):
            shared = n_packets(n)
            wide = condition.loss_mask(n_packets(n + LOOKAHEAD), 3)
            assert np.array_equal(wide[:shared], condition.loss_mask(shared, 3))


def test_a_refused_packet_is_concealed_like_a_lost_one(fake):
    # every bit flipped: the header byte changes and the fake refuses each packet
    x = voice_like(16000, np.random.default_rng(2))
    condition = Condition("flip_all", "bit_errors", {"ber": 1.0})
    out = OpusCodec(6000, lib=fake).process(x, condition, 0)
    assert out.shape == x.shape
    assert np.allclose(out, MARKER / 32768)
    (decoder,) = fake.log.decoders
    assert decoder.calls == [PACKET_BYTES, 0] * n_packets(len(x) + LOOKAHEAD)


def test_bit_errors_in_the_payload_change_the_audio_and_keep_the_length(fake):
    x = voice_like(16000, np.random.default_rng(3))
    clean = OpusCodec(6000, lib=fake).process(x, CONDITIONS["clean"], 1)
    noisy = OpusCodec(6000, lib=fake).process(x, CONDITIONS["ber1e-3"], 1)
    assert noisy.shape == clean.shape
    assert not np.array_equal(noisy, clean)


def test_a_short_decode_is_padded_with_zeros_to_the_packet_length():
    class Short:
        def decode(self, data, frame_size):
            return np.arange(1, 101, dtype=np.int16).tobytes()

    out = decode_or_conceal(Short(), b"x", FakeOpusError)
    assert out.shape == (640,)
    assert out[:100].tolist() == list(range(1, 101))
    assert not out[100:].any()


def test_the_bitrate_is_measured_from_the_bytes_sent_per_second_of_packets(fake):
    result = OpusCodec(6000, lib=fake).process_full(
        voice_like(16000, np.random.default_rng(4)), CONDITIONS["clean"], 0
    )
    # 1281 bytes per 40 ms packet: 1281 * 8 / 0.04 = 256200 bit/s
    assert result.kbps == pytest.approx(256.2)


def test_the_input_degradation_comes_before_the_encoder(fake):
    x = voice_like(16000, np.random.default_rng(5))
    out = OpusCodec(6000, lib=fake).process(x, CONDITIONS["phone"], 0)
    expected = CONDITIONS["phone"].degrade_input(x, 0)
    assert np.allclose(out, quantised(expected), atol=1e-9)


def test_a_missing_package_fails_at_construction_with_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "opuslib", None)
    with pytest.raises(OpusUnavailable, match="opuslib cannot be loaded"):
        OpusCodec(6000)


def test_the_bare_exception_of_opuslib_without_libopus_is_wrapped(monkeypatch):
    def bare_exception(name):
        raise Exception("Could not find Opus library. Make sure it is installed.")

    monkeypatch.setattr(codecs.importlib, "import_module", bare_exception)
    with pytest.raises(OpusUnavailable, match="Could not find Opus library"):
        load_opuslib()


@pytest.fixture(scope="module")
def real():
    try:
        return load_opuslib()
    except OpusUnavailable as error:
        pytest.skip(str(error))


@pytest.fixture(scope="module")
def tone():
    return voice_like(2 * 16000, np.random.default_rng(7))


def test_libopus_output_is_time_aligned_with_the_input(real, tone):
    # libopus aligns to the sample or one off; without the compensation the lag is 104
    for bitrate in (6000, 12000):
        out = OpusCodec(bitrate, lib=real).process(tone, CONDITIONS["clean"], 0)
        assert out.shape == tone.shape
        assert abs(alignment_lag(tone, out)) <= 1


def test_libopus_bitrate_is_close_to_the_request(real, tone):
    for bitrate in (6000, 12000):
        result = OpusCodec(bitrate, lib=real).process_full(tone, CONDITIONS["clean"], 0)
        assert result.kbps == pytest.approx(bitrate / 1000, rel=0.1)


def test_libopus_concealment_of_a_lost_packet_is_not_silence(real, tone, monkeypatch):
    codec = OpusCodec(12000, lib=real)
    clean = codec.process(tone, CONDITIONS["clean"], 0)
    level = [
        np.sqrt(np.mean(clean[640 * k : 640 * (k + 1)] ** 2))
        for k in range(len(clean) // 640)
    ]
    # a packet inside loud speech, whose predecessor is loud too
    lost_packet = 1 + int(np.argmax(np.minimum(level[:-1], level[1:])))

    def one_lost_packet(self, n, seed):
        mask = np.zeros(n, dtype=bool)
        mask[lost_packet] = True
        return mask

    monkeypatch.setattr(Condition, "loss_mask", one_lost_packet)
    lossy = codec.process(tone, LOSS30, 0)
    segment = slice(640 * lost_packet, 640 * (lost_packet + 1))
    assert np.sqrt(np.mean(lossy[segment] ** 2)) > 0.2 * level[lost_packet - 1]
    assert not np.array_equal(lossy[segment], clean[segment])


def test_libopus_survives_bit_errors_in_every_byte_and_keeps_the_length(real, tone):
    for seed in range(5):
        out = OpusCodec(6000, lib=real).process(tone, CONDITIONS["ber5e-2"], seed)
        assert out.shape == tone.shape


def test_libopus_settings_are_those_asked_for(real):
    settings = OpusCodec(6000, lib=real).settings()
    assert (settings["vbr"], settings["complexity"], settings["inband_fec"]) == (
        0,
        10,
        0,
    )
    assert abs(settings["bitrate_bps"] - 6000) <= 100
    assert settings["lookahead"] > 0
