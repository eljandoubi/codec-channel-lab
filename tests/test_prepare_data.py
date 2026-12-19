import hashlib
import io
import json
import os
import tarfile

import pytest

from codec_channel.data import build_manifest


@pytest.fixture
def served(tmp_path, smoke_script):
    """A folder with a tiny test-clean.tar.gz, as a file:// base URL."""
    source = smoke_script.make_tree(
        tmp_path / "source",
        speakers={"test-clean": 2},
        chapters=1,
        utts_per_chapter=2,
        seconds=(1.0, 1.5),
    )
    folder = tmp_path / "served"
    folder.mkdir()
    archive = folder / "test-clean.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / "LibriSpeech", arcname="LibriSpeech")
    return folder, archive


def add_member(tar, name, data=b"x", kind=tarfile.REGTYPE, link=""):
    info = tarfile.TarInfo(name)
    info.size = len(data) if kind == tarfile.REGTYPE else 0
    info.type = kind
    info.linkname = link
    tar.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)


def test_the_defaults_name_the_openslr_folder_and_the_three_subsets(prepare_script):
    assert prepare_script.BASE_URL == "https://www.openslr.org/resources/12/"
    assert prepare_script.SUBSETS == ("train-clean-100", "dev-clean", "test-clean")


def test_a_subset_is_downloaded_extracted_and_recorded(
    tmp_path, prepare_script, served
):
    folder, archive = served
    root = tmp_path / "data"
    prepare_script.prepare(root, ("test-clean",), f"file://{folder}/")
    utterances = build_manifest(root, "test-clean")
    assert len(utterances) == 4 and {u.speaker for u in utterances} == {"3000", "3001"}
    record = json.loads((root / "downloads.json").read_text())["test-clean"]
    assert record["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert record["bytes"] == archive.stat().st_size
    assert record["url"] == f"file://{folder}/test-clean.tar.gz"
    assert record["members"] > 4
    assert not (root / "test-clean.tar.gz").exists()
    assert not list(root.glob("*.part"))


def test_keep_archives_leaves_the_downloaded_file(tmp_path, prepare_script, served):
    folder, _ = served
    root = tmp_path / "data"
    prepare_script.prepare(
        root, ("test-clean",), f"file://{folder}/", keep_archives=True
    )
    assert (root / "test-clean.tar.gz").exists()


def test_a_subset_that_is_already_there_is_skipped_without_a_download(
    tmp_path, prepare_script, served, capsys
):
    folder, archive = served
    root = tmp_path / "data"
    prepare_script.prepare(root, ("test-clean",), f"file://{folder}/")
    archive.unlink()
    prepare_script.prepare(root, ("test-clean",), f"file://{folder}/")
    assert "test-clean: already extracted, skipped" in capsys.readouterr().out


def test_a_folder_with_audio_and_no_finished_extraction_is_refused_not_skipped(
    tmp_path, prepare_script, served
):
    folder, _ = served
    root = tmp_path / "data"
    leftover = root / "LibriSpeech" / "test-clean" / "3000" / "1"
    leftover.mkdir(parents=True)
    (leftover / "3000-1-0000.flac").write_bytes(b"cut short")
    with pytest.raises(ValueError, match="no finished extraction of test-clean"):
        prepare_script.prepare(root, ("test-clean",), f"file://{folder}/")
    assert not (root / "downloads.json").exists()


def test_a_download_stops_at_max_bytes_and_says_it_is_partial(tmp_path, prepare_script):
    source = tmp_path / "source.bin"
    source.write_bytes(os.urandom(3000))
    url = f"file://{source}"
    cut = prepare_script.download(url, tmp_path / "cut.bin", max_bytes=1000)
    expected = source.read_bytes()[:1000]
    assert (tmp_path / "cut.bin").read_bytes() == expected
    assert cut["bytes"] == 1000 and cut["partial"] is True
    assert cut["sha256"] == hashlib.sha256(expected).hexdigest()
    exact = prepare_script.download(url, tmp_path / "exact.bin", max_bytes=3000)
    assert exact["bytes"] == 3000 and "partial" not in exact
    whole = prepare_script.download(url, tmp_path / "whole.bin")
    assert whole["bytes"] == 3000 and "partial" not in whole


def test_a_cut_archive_keeps_the_members_read_whole_and_drops_the_one_it_ends_in(
    tmp_path, prepare_script
):
    folder = "LibriSpeech/test-clean/3000/1"
    payloads = {f"{folder}/{n}.flac": os.urandom(50_000) for n in "abcd"}
    archive = tmp_path / "cut.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in payloads.items():
            add_member(tar, name, data)
    raw = archive.read_bytes()
    archive.write_bytes(raw[: len(raw) * 6 // 10])
    root = tmp_path / "data"
    assert prepare_script.extract_archive(archive, root, partial=True) == 2
    kept = sorted((root / folder).glob("*.flac"))
    assert [p.name for p in kept] == ["a.flac", "b.flac"]
    assert all(p.read_bytes() == payloads[f"{folder}/{p.name}"] for p in kept)
    with pytest.raises((EOFError, tarfile.ReadError)):
        prepare_script.extract_archive(archive, tmp_path / "strict")


def test_a_partial_download_is_recorded_as_partial_and_the_next_run_skips_it(
    tmp_path, prepare_script, served, capsys
):
    folder, archive = served
    root = tmp_path / "data"
    cut = len(archive.read_bytes()) * 9 // 10
    prepare_script.prepare(root, ("test-clean",), f"file://{folder}/", max_bytes=cut)
    record = json.loads((root / "downloads.json").read_text())["test-clean"]
    assert record["partial"] is True and record["bytes"] == cut
    assert record["sha256"] == hashlib.sha256(archive.read_bytes()[:cut]).hexdigest()
    assert 0 < len(build_manifest(root, "test-clean")) <= 4
    prepare_script.prepare(root, ("test-clean",), f"file://{folder}/")
    assert "test-clean: already extracted, skipped" in capsys.readouterr().out


def test_an_archive_left_by_an_earlier_run_is_reused_not_downloaded_again(
    tmp_path, prepare_script, served
):
    folder, archive = served
    root = tmp_path / "data"
    root.mkdir()
    (root / "test-clean.tar.gz").write_bytes(archive.read_bytes())
    archive.unlink()
    prepare_script.prepare(root, ("test-clean",), f"file://{folder}/")
    assert len(build_manifest(root, "test-clean")) == 4


def test_a_download_that_fails_leaves_no_partial_file(tmp_path, prepare_script):
    root = tmp_path / "data"
    with pytest.raises(OSError):
        prepare_script.prepare(root, ("dev-clean",), f"file://{tmp_path}/nothing/")
    assert list(root.glob("*")) == []


@pytest.mark.parametrize(
    "url", ["http://www.openslr.org/x.tar.gz", "ftp://host/x", "x"]
)
def test_only_https_and_file_urls_are_accepted(prepare_script, url, tmp_path):
    with pytest.raises(ValueError, match="must start with"):
        prepare_script.download(url, tmp_path / "x.tar.gz")


@pytest.mark.parametrize(
    ("name", "kind", "link"),
    [
        ("../escape.txt", tarfile.REGTYPE, ""),
        ("/tmp/absolute.txt", tarfile.REGTYPE, ""),
        ("LibriSpeech/../../escape.txt", tarfile.REGTYPE, ""),
        ("LibriSpeech/link", tarfile.SYMTYPE, "/etc/passwd"),
        ("LibriSpeech/hard", tarfile.LNKTYPE, "LibriSpeech/x"),
    ],
)
def test_a_member_that_leaves_the_root_or_is_a_link_is_refused(
    tmp_path, prepare_script, name, kind, link
):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        add_member(tar, "LibriSpeech/fine.txt")
        add_member(tar, name, kind=kind, link=link)
    root = tmp_path / "data"
    with pytest.raises(ValueError, match="leaves"):
        prepare_script.extract_archive(archive, root)
    assert not (tmp_path / "escape.txt").exists()


def test_members_before_a_bad_one_stay_inside_the_root(tmp_path, prepare_script):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        add_member(tar, "LibriSpeech/fine.txt", b"ok")
        add_member(tar, "../escape.txt")
    root = tmp_path / "data"
    with pytest.raises(ValueError):
        prepare_script.extract_archive(archive, root)
    assert (root / "LibriSpeech" / "fine.txt").read_bytes() == b"ok"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.tar.gz", "data"]


def test_the_command_prints_the_root(tmp_path, prepare_script, served, capsys):
    folder, _ = served
    root = tmp_path / "data"
    argv = ["--root", str(root), "--subsets", "test-clean", "--base-url"]
    assert prepare_script.main([*argv, f"file://{folder}/"]) == 0
    assert capsys.readouterr().out.strip().endswith(str(root))
