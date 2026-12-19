import math

import pytest
import torch
from torch import nn

from codec_channel.codecs import OpusCodec
from codec_channel.cost import (
    codebook_floats,
    count_macs,
    count_parameters,
    decoder_gmac_per_second,
    encodec_rtf,
    encoder_gmac_per_second,
    model_cost,
    opus_rtf,
    real_time_factor,
)
from fake_opus import make_fake_lib


def textbook_macs(module, x):
    """MACs from the layer shapes: convolutions, transposed convolutions and LSTMs."""
    total = 0

    def conv(m, args, out):
        nonlocal total
        batch, _, length = out.shape
        total += (
            batch
            * length
            * m.out_channels
            * (m.in_channels // m.groups)
            * m.kernel_size[0]
        )

    def transposed(m, args, out):
        nonlocal total
        batch, _, length = args[0].shape
        total += (
            batch
            * length
            * m.in_channels
            * (m.out_channels // m.groups)
            * m.kernel_size[0]
        )

    def lstm(m, args, out):
        nonlocal total
        steps, batch = args[0].shape[:2]
        h = m.hidden_size
        first = 4 * h * (m.input_size + h)
        later = (m.num_layers - 1) * 4 * h * (h + h)
        total += steps * batch * (first + later)

    handles = []
    for m in module.modules():
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.ConvTranspose1d):
            handles.append(m.register_forward_hook(transposed))
        elif isinstance(m, nn.LSTM):
            handles.append(m.register_forward_hook(lstm))
    with torch.inference_mode():
        module(x)
    for handle in handles:
        handle.remove()
    return total


def scripted_clock(durations):
    """A clock whose consecutive start and end readings are 'durations' apart."""
    readings, now = [], 0.0
    for d in durations:
        readings += [now, now + d]
        now += d + 1.0
    return iter(readings).__next__


def test_macs_of_small_layers_match_hand_calculations():
    # output length 8: 2 channels * 1 channel * kernel 3 * 8 positions
    assert count_macs(nn.Conv1d(1, 2, 3), torch.zeros(1, 1, 10)) == 2 * 1 * 3 * 8
    # each of the 10 input positions meets 4 * 3 * 4 weights
    transposed = nn.ConvTranspose1d(4, 3, 4, stride=2)
    assert count_macs(transposed, torch.zeros(1, 4, 10)) == 10 * 4 * 3 * 4
    assert count_macs(nn.Linear(6, 5), torch.zeros(1, 7, 6)) == 7 * 6 * 5
    # two layers, 5 steps, each step 4 gates of size 8 over input 8 plus state 8
    lstm = nn.LSTM(8, 8, num_layers=2)
    assert count_macs(lstm, torch.zeros(5, 1, 8)) == 5 * 2 * 4 * 8 * (8 + 8)
    assert count_macs(nn.ELU(), torch.zeros(1, 1, 10)) == 0


def test_the_lstm_is_counted_whatever_the_global_onednn_setting(monkeypatch):
    monkeypatch.setattr(torch.backends.mkldnn, "enabled", True)
    lstm = nn.LSTM(8, 8)
    assert count_macs(lstm, torch.zeros(3, 1, 8)) == 3 * 4 * 8 * (8 + 8)
    assert torch.backends.mkldnn.enabled is True


def test_the_macs_of_the_encoder_and_decoder_equal_the_sum_over_their_layers(
    encodec_model,
):
    wav = torch.zeros(1, 1, 24000)
    emb = torch.zeros(1, 128, 75)
    assert count_macs(encodec_model.encoder, wav) == textbook_macs(
        encodec_model.encoder, wav
    )
    assert count_macs(encodec_model.decoder, emb) == textbook_macs(
        encodec_model.decoder, emb
    )
    expected = textbook_macs(encodec_model.encoder, wav) / 1e9
    assert encoder_gmac_per_second(encodec_model, seconds=1.0) == pytest.approx(
        expected
    )
    expected = textbook_macs(encodec_model.decoder, emb) / 1e9
    assert decoder_gmac_per_second(encodec_model, seconds=1.0) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("n_q", [2, 4, 8])
def test_the_whole_encode_call_adds_the_search_of_the_nearest_codebook_entry(
    encodec_model, n_q
):
    network = encoder_gmac_per_second(encodec_model, seconds=1.0)
    whole = encoder_gmac_per_second(encodec_model, seconds=1.0, n_q=n_q)
    # per frame and codebook, a distance to each of 1024 entries of 128 numbers
    search = n_q * 75 * 1024 * 128
    assert round((whole - network) * 1e9) == search


def test_gmac_per_second_hardly_depends_on_the_counted_duration(encodec_model):
    short = encoder_gmac_per_second(encodec_model, seconds=1.0)
    long = encoder_gmac_per_second(encodec_model, seconds=2.0)
    assert abs(short / long - 1.0) < 0.02


def test_stored_floats_parameters_and_size_by_hand(encodec_model):
    assert codebook_floats(encodec_model, 2) == 2 * 1024 * 128
    assert codebook_floats(encodec_model, 8) == 8 * 1024 * 128
    assert count_parameters(encodec_model.quantizer) == 0
    cost = model_cost(encodec_model, 2, seconds=1.0)
    assert cost["encoder_parameters"] == 7_425_792
    assert cost["decoder_parameters"] == 7_426_018
    assert cost["quantizer_parameters"] == 0
    assert cost["codebook_floats"] == 262_144
    assert cost["bitrate_kbps"] == 1.5
    # (7425792 + 7426018 + 262144) floats at 4 bytes each
    assert cost["size_mb_fp32"] == pytest.approx(60.455816)
    assert cost["counted_seconds"] == 1.0
    assert cost["encoder_gmac_per_second"] > 0
    assert cost["decoder_gmac_per_second"] > 0


def test_the_real_time_factor_is_the_median_of_the_timed_runs_only():
    seen = []
    # two warm-up runs of 100 and 200 seconds are ignored; timed: 3, 1, 5, 2, 4
    clock = scripted_clock([100, 200, 3, 1, 5, 2, 4])
    factor = real_time_factor(
        lambda: seen.append(torch.get_num_threads()),
        audio_seconds=2.0,
        threads=1,
        repeats=5,
        warmup=2,
        clock=clock,
    )
    assert factor == 3 / 2.0
    assert seen == [1] * 7


def test_the_thread_count_is_restored_even_when_the_call_fails():
    before = torch.get_num_threads()

    def fail():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        real_time_factor(fail, 1.0, threads=before + 1)
    assert torch.get_num_threads() == before
    with pytest.raises(ValueError, match="at least one timed run"):
        real_time_factor(lambda: None, 1.0, repeats=0)


def test_encodec_rtf_times_encoding_and_decoding_on_a_copy(encodec_model):
    before = {k: v.clone() for k, v in encodec_model.state_dict().items()}
    factors = encodec_rtf(encodec_model, 4, seconds=1.0, repeats=2, warmup=1)
    assert set(factors) == {"encode", "decode", "roundtrip_16k"}
    assert all(math.isfinite(v) and v > 0 for v in factors.values())
    assert encodec_model.bandwidth is None
    assert all(torch.equal(v, encodec_model.state_dict()[k]) for k, v in before.items())


def test_the_round_trip_is_timed_through_the_process_path_of_the_study():
    lib = make_fake_lib()
    factors = opus_rtf(OpusCodec(6000, lib=lib), seconds=1.0, repeats=3, warmup=1)
    assert set(factors) == {"encode", "decode", "roundtrip_16k"}
    assert all(math.isfinite(v) and v > 0 for v in factors.values())
    # one encoder and one decoder for the two loops, then process() builds its own
    # for each of the 1 warm-up and 3 timed runs
    assert len(lib.log.encoders) == 1 + 4
    assert len(lib.log.decoders) == 1 + 4
