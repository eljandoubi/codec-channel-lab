import json

import numpy as np
import pytest
import soundfile as sf

from codec_channel.data import (
    Utterance,
    build_manifest,
    ids_sha256,
    read_manifest,
    select_eval_set,
    write_manifest,
)


def utt(speaker, n, duration, subset="test-clean"):
    return Utterance(f"{speaker}-100-{n:04d}", str(speaker), subset, duration)


def toy_manifest(n_speakers=12, durations=(2.0, 3.0, 5.5, 8.0, 9.5)):
    return [
        utt(s, i, d) for s in range(1, n_speakers + 1) for i, d in enumerate(durations)
    ]


def test_utterance_path_and_chapter_follow_the_librispeech_layout():
    u = Utterance("1089-134686-0000", "1089", "test-clean", 5.0)
    assert u.chapter == "134686"
    assert u.path == "LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac"


@pytest.mark.parametrize(
    ("uid", "speaker"), [("1089-134686-0000", "1090"), ("abc", "abc"), ("1-2", "1")]
)
def test_utterance_rejects_ids_that_do_not_match_the_layout(uid, speaker):
    with pytest.raises(ValueError, match="not <speaker>-<chapter>-<number>"):
        Utterance(uid, speaker, "test-clean", 1.0)


def test_ids_digest_matches_sha256_of_the_sorted_joined_ids():
    # digest of "1089-134686-0000\n1089-134686-0001" taken from shasum -a 256
    expected = "7f26e60ae61669d4675b7c7f785871fe88a0d8ec8140c4419fef504b5375f5a7"
    ids = ["1089-134686-0001", "1089-134686-0000"]
    assert ids_sha256(ids) == expected
    assert ids_sha256(reversed(ids)) == expected


def test_manifest_lists_every_file_with_its_true_duration(smoke_root):
    manifest = build_manifest(smoke_root, "test-clean")
    assert len(manifest) == 10 * 2 * 2
    assert [u.id for u in manifest] == sorted(u.id for u in manifest)
    assert len({u.speaker for u in manifest}) == 10
    for u in manifest:
        samples, rate = sf.read(smoke_root / u.path, dtype="float32")
        assert rate == 16000
        assert u.duration == pytest.approx(len(samples) / 16000, abs=1e-6)
        assert u.subset == "test-clean"


def test_manifest_round_trips_through_json(smoke_root, tmp_path):
    manifest = build_manifest(smoke_root, "dev-clean")
    path = write_manifest(tmp_path, "dev-clean", manifest)
    assert path.name == "manifest_dev-clean.json"
    assert read_manifest(path) == manifest
    stored = json.loads(path.read_text())
    assert stored["n_utterances"] == len(manifest)
    assert stored["ids_sha256"] == ids_sha256(u.id for u in manifest)


def test_read_manifest_rejects_a_count_or_an_id_that_was_edited(tmp_path):
    path = write_manifest(tmp_path, "test-clean", toy_manifest(2))
    stored = json.loads(path.read_text())

    stored["n_utterances"] += 1
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="count"):
        read_manifest(path)

    stored["n_utterances"] -= 1
    stored["utterances"][0]["id"] = "1-100-9999"
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="digest"):
        read_manifest(path)


def test_write_manifest_refuses_utterances_of_another_subset(tmp_path):
    with pytest.raises(ValueError, match="another subset"):
        write_manifest(tmp_path, "dev-clean", [utt(1, 0, 4.0)])


def test_build_manifest_needs_files_16k_mono_in_the_right_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path, "test-clean")
    folder = tmp_path / "LibriSpeech" / "test-clean" / "7" / "8"
    folder.mkdir(parents=True)
    sf.write(folder / "7-8-0000.flac", np.zeros(8000, dtype="float32"), 8000)
    with pytest.raises(ValueError, match="16000 Hz"):
        build_manifest(tmp_path, "test-clean")
    (folder / "7-8-0000.flac").unlink()
    sf.write(folder / "7-9-0000.flac", np.zeros(16000, dtype="float32"), 16000)
    with pytest.raises(ValueError, match="wrong chapter"):
        build_manifest(tmp_path, "test-clean")


def test_selection_keeps_the_duration_window_the_speaker_cap_and_the_count():
    chosen = select_eval_set(toy_manifest(), n=10)
    assert len(chosen) == 10
    assert all(3.0 <= u.duration <= 8.0 for u in chosen)
    per_speaker = {}
    for u in chosen:
        per_speaker[u.speaker] = per_speaker.get(u.speaker, 0) + 1
    assert max(per_speaker.values()) == 2
    assert len(per_speaker) == 5
    assert [u.id for u in chosen] == sorted(u.id for u in chosen)


def test_selection_window_includes_both_ends_and_excludes_just_outside():
    manifest = [utt(1, i, d) for i, d in enumerate((2.999, 3.0, 8.0, 8.001))]
    assert [u.duration for u in select_eval_set(manifest, n=10)] == [3.0, 8.0]


def test_selection_depends_on_the_manifest_and_the_seed_only():
    manifest = toy_manifest()
    shuffled = [
        manifest[i] for i in np.random.default_rng(9).permutation(len(manifest))
    ]
    assert select_eval_set(shuffled, n=10) == select_eval_set(manifest, n=10)
    by_seed = {tuple(select_eval_set(manifest, n=10, seed=s)) for s in range(6)}
    assert len(by_seed) > 1


def test_selection_returns_what_exists_when_the_set_is_smaller_than_n():
    manifest = toy_manifest(n_speakers=3)
    assert len(select_eval_set(manifest, n=80)) == 3 * 2


def test_selection_refuses_utterances_outside_test_clean():
    manifest = [*toy_manifest(2), utt(99, 0, 5.0, subset="dev-clean")]
    with pytest.raises(ValueError, match="test-clean"):
        select_eval_set(manifest)
