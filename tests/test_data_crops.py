import numpy as np
import pytest
import soundfile as sf

from codec_channel.data import (
    Crop,
    CropSampler,
    SplitError,
    Utterance,
    load_crops,
    read_audio,
)


def utt(n, duration, subset="train-clean-100"):
    return Utterance(f"1-100-{n:04d}", "1", subset, duration)


def test_a_batch_is_a_function_of_the_pool_the_seed_and_the_step(manifests):
    sampler = CropSampler(manifests["train-clean-100"], "train")
    uninterrupted = [sampler.batch(0, step) for step in range(6)]
    resumed = CropSampler(manifests["train-clean-100"], "train")
    assert [resumed.batch(0, step) for step in (3, 4, 5)] == uninterrupted[3:]
    assert uninterrupted[0] != uninterrupted[1]
    assert sampler.batch(1, 0) != sampler.batch(0, 0)


def test_the_listing_order_of_the_manifest_does_not_change_the_batches(manifests):
    train = manifests["train-clean-100"]
    shuffled = [train[i] for i in np.random.default_rng(0).permutation(len(train))]
    a = CropSampler(train, "train").batch(2, 7)
    b = CropSampler(shuffled, "train").batch(2, 7)
    assert a == b


def test_crops_lie_inside_their_utterance_and_have_the_requested_length(manifests):
    sampler = CropSampler(manifests["train-clean-100"], "train", crop_seconds=1.5)
    for step in range(20):
        batch = sampler.batch(0, step, batch_size=8)
        assert len(batch) == 8
        for crop in batch:
            assert crop.length == 24000
            assert 0 <= crop.start
            assert crop.start + crop.length <= crop.utterance.n_samples


def test_a_batch_has_distinct_utterances_while_the_pool_is_large_enough(manifests):
    batch = CropSampler(manifests["train-clean-100"], "train").batch(0, 0)
    assert len({c.utterance.id for c in batch}) == 16


def test_a_small_pool_repeats_utterances_and_covers_every_offset():
    sampler = CropSampler([utt(0, 1.5)], "train")
    starts = [c.start for s in range(100) for c in sampler.batch(0, s, batch_size=2)]
    # offsets are uniform on 0..8000: each tenth of the range is hit
    assert min(starts) < 800
    assert max(starts) > 7200
    assert max(starts) <= 8000


def test_utterances_shorter_than_the_crop_are_never_drawn():
    pool = [utt(0, 0.5), utt(1, 1.0), utt(2, 2.0)]
    sampler = CropSampler(pool, "train")
    drawn = {c.utterance.id for s in range(30) for c in sampler.batch(0, s, 4)}
    assert drawn == {"1-100-0001", "1-100-0002"}
    with pytest.raises(ValueError, match="no utterance"):
        CropSampler([utt(0, 0.5)], "train")


def test_the_validation_crops_are_fixed_and_depend_on_the_seed(manifests):
    sampler = CropSampler(manifests["dev-clean"], "valid")
    crops = sampler.fixed(n=64, seed=0)
    assert len(crops) == 64
    assert sampler.fixed(n=64, seed=0) == crops
    assert sampler.fixed(n=64, seed=1) != crops


@pytest.mark.parametrize("purpose", ["train", "valid"])
def test_test_clean_cannot_enter_training_or_validation(manifests, purpose):
    with pytest.raises(SplitError, match=r"\(test-clean\) for " + purpose):
        CropSampler(manifests["test-clean"], purpose)


def test_each_purpose_reads_only_its_own_subset(manifests):
    with pytest.raises(SplitError, match="valid reads dev-clean only"):
        CropSampler(manifests["train-clean-100"], "valid")
    with pytest.raises(SplitError, match="train reads train-clean-100 only"):
        CropSampler(manifests["dev-clean"], "train")
    with pytest.raises(ValueError, match="unknown purpose"):
        CropSampler(manifests["dev-clean"], "test")


def test_a_test_clean_read_is_refused_before_any_file_access(tmp_path):
    crop = Crop(Utterance("1-100-0000", "1", "test-clean", 5.0), 0, 16000)
    missing_root = tmp_path / "nowhere"
    for purpose in ("train", "valid"):
        with pytest.raises(SplitError, match="test-clean"):
            read_audio(missing_root, crop.utterance, purpose)
        with pytest.raises(SplitError, match="test-clean"):
            load_crops(missing_root, [crop], purpose)


def test_read_audio_returns_the_requested_slice_as_float32(smoke_root, manifests):
    u = manifests["test-clean"][3]
    full, _ = sf.read(smoke_root / u.path, dtype="float32")
    assert read_audio(smoke_root, u, "eval").shape == full.shape
    part = read_audio(smoke_root, u, "eval", start=1000, frames=500)
    assert part.dtype == np.float32
    assert np.array_equal(part, full[1000:1500])


def test_load_crops_stacks_the_slices_in_order(smoke_root, manifests):
    crops = CropSampler(manifests["train-clean-100"], "train").batch(0, 0, 4)
    batch = load_crops(smoke_root, crops, "train")
    assert batch.shape == (4, 16000)
    assert batch.dtype == np.float32
    for row, crop in zip(batch, crops, strict=True):
        full, _ = sf.read(smoke_root / crop.utterance.path, dtype="float32")
        assert np.array_equal(row, full[crop.start : crop.start + crop.length])


def test_a_crop_past_the_end_of_its_file_is_an_error(smoke_root, manifests):
    u = manifests["train-clean-100"][0]
    crop = Crop(u, u.n_samples - 10, 100)
    with pytest.raises(ValueError, match="past the end"):
        load_crops(smoke_root, [crop], "train")


@pytest.mark.parametrize(
    ("shape", "rate", "message"),
    [((800, 2), 16000, "2 channels"), ((800,), 8000, "8000 Hz")],
)
def test_a_file_that_is_not_16k_mono_is_refused(tmp_path, shape, rate, message):
    folder = tmp_path / "LibriSpeech" / "train-clean-100" / "7" / "8"
    folder.mkdir(parents=True)
    sf.write(folder / "7-8-0000.flac", np.zeros(shape, dtype="float32"), rate)
    u = Utterance("7-8-0000", "7", "train-clean-100", 0.05)
    with pytest.raises(ValueError, match=message):
        read_audio(tmp_path, u, "train")
