import copy
import math

import numpy as np
import pytest
import torch
import torchaudio.functional as taf
from encodec import EncodecModel
from torch import nn

from codec_channel import codecs as codecs_module
from codec_channel.channel import n_packets, substream
from codec_channel.codecs import (
    EncodecCodec,
    InputOnly,
    choose_device,
    conceal,
    damage_stream,
    fit_length,
    get_encodec,
    lost_frames,
    match_output_level,
    random_encodec,
    settle_weight_norm,
    state_dict_sha256,
)
from codec_channel.conditions import CONDITIONS, Condition, pair_seed
from codec_channel.degrade import add_noise, telephone
from codec_channel.synthetic import voice_like

LOSS30 = CONDITIONS["loss30"]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def frames(values):
    """A (1, 1, F) embedding with one value per frame."""
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, -1)


def test_a_fresh_model_cannot_be_copied_until_its_weights_are_settled():
    model = EncodecModel._get_model(
        [1.5, 3.0], 24000, 1, True, "weight_norm", False, None, "fresh"
    )
    with pytest.raises(RuntimeError, match="graph leaves"):
        copy.deepcopy(model)
    copied = copy.deepcopy(settle_weight_norm(model))
    assert sum(p.numel() for p in copied.decoder.parameters()) == 7_426_018


def reference(model, x, n_q, condition=CONDITIONS["clean"], seed=0, decoder=None):
    """Library round trip with the stream damage written out by hand, no codec class."""
    n = len(x)
    wav24 = taf.resample(torch.from_numpy(x), 16000, 24000)[None, None]
    with torch.inference_mode():
        saved = model.bandwidth
        model.set_target_bandwidth(n_q * 0.75)
        ((codes, scale),) = model.encode(wav24)
        model.bandwidth = saved
        codes = codes[0].numpy()
        lost = np.repeat(condition.loss_mask(n_packets(n), seed), 3)[: codes.shape[-1]]
        codes = condition.flip_tokens(codes, 10, seed)
        emb = model.quantizer.decode(torch.from_numpy(codes)[:, None])
        emb[..., torch.from_numpy(lost)] = 0.0
        out = (decoder or model.decoder)(emb)
        if scale is not None:
            out = out * scale.view(-1, 1, 1)
        back = taf.resample(out[0, :, : wav24.shape[-1]], 24000, 16000)
    return fit_length(back[0].numpy(), n)


def test_conceal_zero_repeat_and_interp_on_a_run_between_received_frames():
    emb = frames([10, 20, 30, 40, 50])
    lost = np.array([False, True, True, True, False])
    assert conceal(emb, lost, "zero").flatten().tolist() == [10, 0, 0, 0, 50]
    assert conceal(emb, lost, "ft").flatten().tolist() == [10, 0, 0, 0, 50]
    assert conceal(emb, lost, "repeat").flatten().tolist() == [10, 10, 10, 10, 50]
    # weights 1/4, 2/4, 3/4 from frame 0 (10) to frame 4 (50)
    assert conceal(emb, lost, "interp").flatten().tolist() == [10, 20, 30, 40, 50]


def test_conceal_at_the_start_repeats_zeros_and_interp_ramps_up_from_zero():
    emb = frames([10, 20, 30, 40, 50])
    lost = np.array([True, True, False, False, False])
    assert conceal(emb, lost, "repeat").flatten().tolist() == [0, 0, 30, 40, 50]
    # a virtual zero frame at index -1 and frame 2 (30): ramp 10, 20
    out = conceal(emb, lost, "interp").flatten().tolist()
    assert out == pytest.approx([10, 20, 30, 40, 50])


def test_conceal_at_the_end_repeats_the_last_received_frame_in_both_modes():
    emb = frames([10, 20, 30, 40, 50])
    lost = np.array([False, False, False, True, True])
    expected = [10, 20, 30, 30, 30]
    assert conceal(emb, lost, "repeat").flatten().tolist() == expected
    assert conceal(emb, lost, "interp").flatten().tolist() == expected


def test_conceal_with_everything_lost_or_nothing_lost():
    emb = frames([10, 20, 30])
    for mode in ("zero", "repeat", "interp", "ft"):
        assert not conceal(emb, np.ones(3, dtype=bool), mode).any()
        assert torch.equal(conceal(emb, np.zeros(3, dtype=bool), mode), emb)


def test_conceal_works_on_the_frame_axis_for_every_batch_item_and_channel():
    # values linear in the frame index: interpolation restores them exactly
    b, d, f = np.meshgrid(np.arange(2), np.arange(3), np.arange(7), indexing="ij")
    emb = torch.tensor(100 * b + 10 * d + f, dtype=torch.float32)
    lost = np.array([False, True, True, False, True, False, False])
    assert torch.allclose(conceal(emb, lost, "interp"), emb, atol=1e-4)
    zeroed = conceal(emb, lost, "zero")
    assert torch.equal(zeroed[..., ~lost], emb[..., ~lost])
    assert not zeroed[..., lost].any()
    assert zeroed.dtype == emb.dtype


def test_conceal_rejects_an_unknown_mode_and_a_wrong_number_of_flags():
    with pytest.raises(ValueError, match="unknown mode"):
        conceal(frames([1, 2]), np.zeros(2, dtype=bool), "mute")
    with pytest.raises(ValueError, match="3 flags for 2 frames"):
        conceal(frames([1, 2]), np.zeros(3, dtype=bool), "zero")


def test_a_lost_packet_removes_its_three_frames_and_the_tail_is_cut():
    mask = np.array([False, True, False])
    assert lost_frames(mask, 9).tolist() == [False] * 3 + [True] * 3 + [False] * 3
    assert lost_frames(mask, 7).tolist() == [False] * 3 + [True] * 3 + [False]
    with pytest.raises(ValueError, match="cannot hold"):
        lost_frames(mask, 10)


def test_fit_length_cuts_or_pads_with_zeros():
    x = np.array([1.0, 2.0, 3.0])
    assert fit_length(x, 2).tolist() == [1.0, 2.0]
    assert fit_length(x, 5).tolist() == [1.0, 2.0, 3.0, 0.0, 0.0]


def test_the_random_model_has_the_pretrained_architecture(encodec_model):
    # parameter counts of the 24 kHz model from the spec
    assert sum(p.numel() for p in encodec_model.encoder.parameters()) == 7_425_792
    assert sum(p.numel() for p in encodec_model.decoder.parameters()) == 7_426_018
    assert sum(p.numel() for p in encodec_model.quantizer.parameters()) == 0
    assert encodec_model.frame_rate == 75
    assert encodec_model.quantizer.bins == 1024
    assert encodec_model.sample_rate == 24000
    assert not encodec_model.normalize
    assert not encodec_model.training


def test_the_random_model_is_a_function_of_its_seed():
    a, b, c = random_encodec(1), random_encodec(1), random_encodec(2)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert not torch.equal(
        a.state_dict()["decoder.model.0.conv.conv.weight_v"],
        c.state_dict()["decoder.model.0.conv.conv.weight_v"],
    )


def test_convolution_weights_are_he_normal_and_every_bias_is_zero(encodec_model):
    convs = [
        m
        for m in encodec_model.modules()
        if isinstance(m, nn.Conv1d | nn.ConvTranspose1d)
    ]
    assert len(convs) > 20
    assert all(not m.bias.any() for m in convs if m.bias is not None)
    lstm_biases = [p for name, p in encodec_model.named_parameters() if "bias_" in name]
    assert len(lstm_biases) == 8
    assert not any(p.any() for p in lstm_biases)
    # He normal: standard deviation sqrt(2 / fan in); a transposed convolution
    # sees in_channels * kernel / stride inputs per output sample
    first = next(m for m in encodec_model.decoder.modules() if isinstance(m, nn.Conv1d))
    up = next(
        m for m in encodec_model.decoder.modules() if isinstance(m, nn.ConvTranspose1d)
    )
    fan_first = first.in_channels * first.kernel_size[0]
    fan_up = up.in_channels * up.kernel_size[0] // up.stride[0]
    assert first.weight_v.std().item() == pytest.approx(
        math.sqrt(2 / fan_first), rel=0.03
    )
    assert up.weight_v.std().item() == pytest.approx(math.sqrt(2 / fan_up), rel=0.03)


def test_the_output_level_matches_the_probe_at_6_kbps():
    model = random_encodec(4)
    probe = voice_like(48000, np.random.default_rng(9), 24000)
    wav = torch.from_numpy(probe)[None, None]
    match_output_level(model, wav)
    with torch.inference_mode():
        model.set_target_bandwidth(6.0)
        out = model.decode(model.encode(wav))
    assert rms(out.numpy()) == pytest.approx(rms(probe), rel=1e-4)


def test_the_random_model_gives_varied_codes_and_an_output_at_the_input_level(
    encodec_model, utterance
):
    codec = EncodecCodec(encodec_model, 4)
    wav24 = taf.resample(torch.from_numpy(utterance), 16000, 24000)[None, None]
    with torch.inference_mode():
        codes, _ = codec.encode(wav24)
        emb = encodec_model.quantizer.decode(codes.transpose(0, 1))
        silent = encodec_model.decoder(torch.zeros_like(emb))
    assert all(len(c.unique()) > 20 for c in codes[0])
    assert not silent.any()
    out = codec.process(utterance, CONDITIONS["clean"], 0)
    assert 0.5 < rms(out) / rms(utterance) < 2.0


@pytest.mark.parametrize("n", [16000, 16001, 15999, 8123, 5000, 40000])
def test_output_length_equals_input_length_and_packets_match_frames(encodec_model, n):
    x = voice_like(n, np.random.default_rng(n))
    codec = EncodecCodec(encodec_model, 2, "zero")
    result = codec.process_full(x, LOSS30, 1)
    assert result.wav.shape == (n,)
    assert result.wav.dtype == np.float32
    wav24 = taf.resample(torch.from_numpy(x), 16000, 24000)[None, None]
    with torch.inference_mode():
        n_frames = codec.encode(wav24)[0].shape[-1]
    # 40 ms packets of three frames cover the same samples as 640-sample packets
    assert -(-n_frames // 3) == n_packets(n) == result.n_packets


def test_without_damage_the_output_is_the_library_round_trip(encodec_model, utterance):
    for n_q in (2, 4, 8):
        out = EncodecCodec(encodec_model, n_q).process(
            utterance, CONDITIONS["clean"], 0
        )
        expected = reference(encodec_model, utterance, n_q)
        assert np.allclose(out, expected, atol=1e-5)


def test_zero_mode_removes_the_frames_of_the_lost_packets(encodec_model, utterance):
    seed = pair_seed(3, "1089-134686-0000", LOSS30)
    out = EncodecCodec(encodec_model, 4, "zero").process(utterance, LOSS30, seed)
    expected = reference(encodec_model, utterance, 4, LOSS30, seed)
    assert np.allclose(out, expected, atol=1e-5)


def test_the_modes_differ_on_a_lost_run_and_coincide_without_loss(
    encodec_model, utterance
):
    outs = {
        m: EncodecCodec(encodec_model, 4, m).process(utterance, LOSS30, 5)
        for m in ("zero", "repeat", "interp")
    }
    level = rms(outs["zero"])
    assert rms(outs["zero"] - outs["repeat"]) > 0.05 * level
    assert rms(outs["zero"] - outs["interp"]) > 0.05 * level
    assert rms(outs["repeat"] - outs["interp"]) > 0.05 * level
    for condition in (CONDITIONS["clean"], CONDITIONS["ber1e-2"], CONDITIONS["phone"]):
        same = [
            EncodecCodec(encodec_model, 4, m).process(utterance, condition, 5)
            for m in ("zero", "repeat", "interp")
        ]
        assert np.array_equal(same[0], same[1])
        assert np.array_equal(same[0], same[2])


def test_bit_errors_change_the_output_as_the_flipped_tokens_decode(
    encodec_model, utterance
):
    condition = CONDITIONS["ber1e-2"]
    out = EncodecCodec(encodec_model, 4).process(utterance, condition, 7)
    clean = EncodecCodec(encodec_model, 4).process(utterance, CONDITIONS["clean"], 7)
    assert rms(out - clean) > 0.05 * rms(clean)
    assert np.allclose(
        out, reference(encodec_model, utterance, 4, condition, 7), atol=1e-5
    )


def test_the_input_degradation_is_applied_before_the_encoder(encodec_model, utterance):
    out = EncodecCodec(encodec_model, 4).process(utterance, CONDITIONS["phone"], 0)
    expected = reference(encodec_model, telephone(utterance), 4)
    assert np.allclose(out, expected, atol=1e-5)


def test_the_ft_mode_decodes_zeros_with_the_given_decoder(encodec_model, utterance):
    doubled = copy.deepcopy(encodec_model.decoder)
    last = [m for m in doubled.modules() if isinstance(m, nn.Conv1d)][-1]
    with torch.no_grad():
        last.weight_g.mul_(2.0)
        last.bias.mul_(2.0)
    plain = EncodecCodec(encodec_model, 4, "zero")
    tuned = EncodecCodec(encodec_model, 4, "ft", decoder=doubled)
    # the last layer is linear: doubling its weights and bias doubles the waveform
    clean = CONDITIONS["clean"]
    assert np.allclose(
        tuned.process(utterance, clean, 0),
        2 * plain.process(utterance, clean, 0),
        atol=1e-5,
    )
    out = tuned.process(utterance, LOSS30, 9)
    assert np.allclose(out, 2 * plain.process(utterance, LOSS30, 9), atol=1e-5)
    expected = reference(encodec_model, utterance, 4, LOSS30, 9, decoder=doubled)
    assert np.allclose(out, expected, atol=1e-5)


def test_the_modes_and_the_decoder_argument_go_together(encodec_model):
    with pytest.raises(ValueError, match="needs a decoder"):
        EncodecCodec(encodec_model, 4, "ft")
    with pytest.raises(ValueError, match="take none"):
        EncodecCodec(encodec_model, 4, "zero", decoder=encodec_model.decoder)
    with pytest.raises(ValueError, match="unknown mode"):
        EncodecCodec(encodec_model, 4, "mute")


def test_the_scale_of_a_normalising_model_is_applied_and_never_damaged(utterance):
    model = random_encodec(seed=3, normalize=True)
    codec = EncodecCodec(model, 4)
    wav24 = taf.resample(torch.from_numpy(utterance), 16000, 24000)[None, None]
    with torch.inference_mode():
        _, scale = codec.encode(wav24)
    assert scale.shape == (1, 1)
    for condition in (CONDITIONS["clean"], CONDITIONS["ber1e-2"], LOSS30):
        out = EncodecCodec(model, 4, "zero").process(utterance, condition, 2)
        expected = reference(model, utterance, 4, condition, 2)
        assert np.allclose(out, expected, atol=1e-5)


def test_bitrate_and_name_follow_the_number_of_codebooks(encodec_model):
    codecs = [EncodecCodec(encodec_model, n_q, "repeat") for n_q in (2, 4, 8)]
    assert [c.bitrate_kbps for c in codecs] == [1.5, 3.0, 6.0]
    assert [c.name for c in codecs] == ["enc1.5-repeat", "enc3-repeat", "enc6-repeat"]
    named = EncodecCodec(
        encodec_model, 4, "ft", decoder=encodec_model.decoder, name="enc3-ftclean"
    )
    assert named.name == "enc3-ftclean"
    with pytest.raises(ValueError, match="2.25 kbps"):
        EncodecCodec(encodec_model, 3)


def test_processing_leaves_the_model_and_its_bandwidth_untouched(
    encodec_model, utterance
):
    before = {k: v.clone() for k, v in encodec_model.state_dict().items()}
    encodec_model.set_target_bandwidth(12.0)
    try:
        EncodecCodec(encodec_model, 2).process(utterance, LOSS30, 0)
        assert encodec_model.bandwidth == 12.0
    finally:
        encodec_model.bandwidth = None
    assert all(torch.equal(v, encodec_model.state_dict()[k]) for k, v in before.items())


def test_the_result_counts_packets_and_losses_and_repeats_for_a_seed(
    encodec_model, utterance
):
    codec = EncodecCodec(encodec_model, 4, "interp")
    first = codec.process_full(utterance, LOSS30, 11)
    again = codec.process_full(utterance, LOSS30, 11)
    other = codec.process_full(utterance, LOSS30, 12)
    mask = LOSS30.loss_mask(n_packets(len(utterance)), 11)
    assert (first.n_packets, first.n_lost, first.kbps) == (len(mask), mask.sum(), 3.0)
    assert np.array_equal(first.wav, again.wav)
    assert not np.array_equal(first.wav, other.wav)


def test_noise_conditions_take_the_pool_of_other_utterances(encodec_model, utterance):
    pool = [voice_like(20000 + 1000 * i, np.random.default_rng(i)) for i in range(5)]
    codec = EncodecCodec(encodec_model, 4)
    out = codec.process(utterance, CONDITIONS["babble0"], 0, pool)
    assert out.shape == utterance.shape
    with pytest.raises(ValueError, match="at least 4"):
        codec.process(utterance, CONDITIONS["babble0"], 0)


def test_input_only_returns_the_degraded_input_without_any_codec(utterance):
    reference_input = InputOnly()
    assert reference_input.name == "input"
    assert reference_input.bitrate_kbps is None
    clean = reference_input.process(utterance, CONDITIONS["clean"], 0)
    assert np.array_equal(clean, utterance)
    lossy = reference_input.process(utterance, LOSS30, 0)
    assert np.array_equal(lossy, utterance)
    noisy = reference_input.process(utterance, CONDITIONS["white10"], 4)
    added = noisy.astype(np.float64) - utterance
    snr = 10 * np.log10(np.mean(utterance.astype(np.float64) ** 2) / np.mean(added**2))
    assert snr == pytest.approx(10.0, abs=1e-3)
    assert np.array_equal(
        noisy, add_noise(utterance, 10, "white", substream(4, "input"))
    )


def test_a_hand_made_condition_works_like_a_grid_condition(encodec_model, utterance):
    condition = Condition(
        "mix", "noise_loss", {"noise": "white", "snr_db": 20, "p": 0.1}
    )
    out = EncodecCodec(encodec_model, 2).process(utterance, condition, 0)
    assert out.shape == utterance.shape


def test_input_only_reports_no_bitrate_and_no_packets(utterance):
    result = InputOnly().process_full(utterance, LOSS30, 0)
    assert (result.kbps, result.n_packets, result.n_lost) == (None, 0, 0)
    assert np.array_equal(result.wav, utterance)


def test_the_state_dict_digest_follows_the_documented_byte_layout():
    # sha256 of b'b|torch.int64|(1,)|' + 8 bytes, then b'w|torch.float32|(2,)|' + 8
    # bytes, little endian, computed outside the package
    expected = "e863dd120a85b5a35dc3fed3088b6353964ea5a5bd09530a266b1a85a6db9b07"
    state = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([3])}
    assert state_dict_sha256(state) == expected
    assert state_dict_sha256(dict(reversed(state.items()))) == expected


def test_the_state_dict_digest_changes_with_a_value_a_dtype_a_shape_or_a_name():
    base = {"w": torch.tensor([1.0, 2.0])}
    digests = {
        state_dict_sha256(base),
        state_dict_sha256({"w": torch.tensor([1.0, 2.5])}),
        state_dict_sha256({"w": torch.tensor([1.0, 2.0], dtype=torch.float64)}),
        state_dict_sha256({"w": torch.tensor([[1.0, 2.0]])}),
        state_dict_sha256({"v": torch.tensor([1.0, 2.0])}),
    }
    assert len(digests) == 5


def test_the_state_dict_digest_of_a_model_is_stable_and_seed_dependent():
    a = state_dict_sha256(random_encodec(1).decoder.state_dict())
    assert a == state_dict_sha256(random_encodec(1).decoder.state_dict())
    assert a != state_dict_sha256(random_encodec(2).decoder.state_dict())


def test_damage_stream_without_damage_returns_the_codes_and_no_lost_packet():
    codes = np.array([[0, 1, 1023], [5, 6, 7]])
    damaged, lost = damage_stream(codes, CONDITIONS["clean"], 0, 10, 16000)
    assert np.array_equal(damaged, codes)
    assert lost.tolist() == [False] * 25


@pytest.mark.parametrize(("n_samples", "packets"), [(16000, 25), (16001, 26), (640, 1)])
def test_damage_stream_counts_the_packets_that_cover_the_samples(n_samples, packets):
    damaged, lost = damage_stream(
        np.zeros((2, 3), dtype=np.int64), CONDITIONS["clean"], 0, 10, n_samples
    )
    assert len(lost) == packets


def test_damage_stream_with_certain_loss_and_certain_flips_is_exact():
    condition = Condition("all", "loss_ber", {"p": 1.0, "ber": 1.0})
    codes = np.array([[0, 1, 1023]])
    damaged, lost = damage_stream(codes, condition, 7, 10, 1280)
    assert damaged.tolist() == [[1023, 1022, 0]]
    assert lost.tolist() == [True, True]


def test_the_random_weights_option_gives_the_test_model_and_unknown_ones_fail():
    model = get_encodec("random")
    assert sum(p.numel() for p in model.decoder.parameters()) == 7_426_018
    assert not model.normalize and not model.training
    with pytest.raises(ValueError, match="unknown weights"):
        get_encodec("imagenet")


def test_the_pretrained_option_goes_through_the_library_loader(monkeypatch):
    calls = []
    monkeypatch.setattr(
        codecs_module, "load_encodec", lambda device: calls.append(device) or "model"
    )
    assert get_encodec("pretrained", "cpu") == "model"
    assert calls == ["cpu"]


def test_a_device_name_passes_through_and_auto_picks_cuda_only_when_present():
    assert choose_device("cpu") == "cpu"
    assert choose_device("cuda:1") == "cuda:1"
    assert choose_device("auto") == ("cuda" if torch.cuda.is_available() else "cpu")
