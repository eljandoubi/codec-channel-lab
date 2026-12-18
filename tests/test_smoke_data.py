import hashlib
import re
import sys

import soundfile as sf

NAME = re.compile(r"(\d+)-(\d+)-(\d{4})\.flac")


def flac_files(root, subset):
    return sorted((root / "LibriSpeech" / subset).rglob("*.flac"))


def test_default_tree_has_the_expected_number_of_files(smoke_root):
    # speakers x chapters x utterances per chapter, defaults 2 and 2
    expected = {
        "train-clean-100": 6 * 2 * 2,
        "dev-clean": 3 * 2 * 2,
        "test-clean": 10 * 2 * 2,
    }
    for subset, n in expected.items():
        assert len(flac_files(smoke_root, subset)) == n


def test_names_follow_the_speaker_chapter_utterance_layout(smoke_root, smoke_script):
    for subset in smoke_script.DEFAULT_SPEAKERS:
        for path in flac_files(smoke_root, subset):
            m = NAME.fullmatch(path.name)
            assert m is not None
            assert path.parent.name == m.group(2)
            assert path.parent.parent.name == m.group(1)


def test_audio_is_mono_16k_and_between_3_and_8_seconds(smoke_root, smoke_script):
    for subset in smoke_script.DEFAULT_SPEAKERS:
        for path in flac_files(smoke_root, subset):
            info = sf.info(path)
            assert (info.samplerate, info.channels) == (16000, 1)
            assert 3.0 <= info.duration <= 8.0


def test_subsets_have_disjoint_speakers(smoke_root, smoke_script):
    speakers = {
        subset: {p.parent.parent.name for p in flac_files(smoke_root, subset)}
        for subset in smoke_script.DEFAULT_SPEAKERS
    }
    total = sum(len(s) for s in speakers.values())
    assert total == len(set().union(*speakers.values()))


def test_same_seed_writes_identical_files(tmp_path, smoke_script):
    kwargs = {"speakers": {"test-clean": 1}, "chapters": 1, "utts_per_chapter": 1}
    roots = [
        smoke_script.make_tree(tmp_path / name, seed=seed, **kwargs)
        for name, seed in (("a", 5), ("b", 5), ("c", 6))
    ]
    digest = [
        hashlib.sha256(flac_files(r, "test-clean")[0].read_bytes()).digest()
        for r in roots
    ]
    assert digest[0] == digest[1]
    assert digest[0] != digest[2]


def test_command_line_prints_the_root(tmp_path, monkeypatch, capsys, smoke_script):
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["smoke_data.py", str(out), "--seed", "1"])
    smoke_script.main()
    assert capsys.readouterr().out.strip() == str(out)
    assert (out / "LibriSpeech" / "test-clean").is_dir()
