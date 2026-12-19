import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import pytest

from codec_channel import records
from codec_channel.records import (
    COMMIT_ENV,
    diff_settings,
    float_array,
    git_state,
    read_json,
    run_record,
    to_jsonable,
    write_json,
)


def git(path: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(path), "-c", "commit.gpgsign=false", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("text\n")
    git(tmp_path, "add", "-A")
    git(
        tmp_path,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "commit",
        "-qm",
        "m",
    )
    return tmp_path


def test_nan_becomes_null_and_infinity_becomes_a_string_in_nested_data():
    value = {
        "a": [1.0, float("nan"), float("inf"), float("-inf")],
        "b": (np.float32(2.5), np.int64(3)),
        7: np.array([[1.0, np.nan]]),
    }
    assert to_jsonable(value) == {
        "a": [1.0, None, "inf", "-inf"],
        "b": [2.5, 3],
        "7": [[1.0, None]],
    }


def test_a_result_file_round_trips_nan_and_infinity_as_strict_json(tmp_path):
    path = tmp_path / "out" / "x.json"
    write_json(path, {"values": [1.5, float("nan"), float("inf"), float("-inf")]})
    text = path.read_text()
    assert text.endswith("\n")
    assert "NaN" not in text and "Infinity" not in text
    back = float_array(read_json(path)["values"])
    assert back[0] == 1.5 and np.isnan(back[1])
    assert back[2] == np.inf and back[3] == -np.inf


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary_file(
    tmp_path, monkeypatch
):
    path = tmp_path / "x.json"
    write_json(path, {"v": 1})

    def refuse(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        write_json(path, {"v": 2})
    assert json.loads(path.read_text()) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_a_payload_that_json_cannot_hold_is_refused_before_any_file_exists(tmp_path):
    with pytest.raises(TypeError):
        write_json(tmp_path / "x.json", {"v": object()})
    assert list(tmp_path.iterdir()) == []


def test_diff_settings_names_every_changed_added_and_removed_key():
    old = {"a": 1, "b": {"c": 2, "d": 3}, "same": {"x": [1, 2]}}
    new = {"a": 1, "b": {"c": 5}, "e": 6, "same": {"x": [1, 2]}}
    assert diff_settings(old, new) == [
        "b.c: 2 -> 5",
        "b.d: 3 -> (missing)",
        "e: (missing) -> 6",
    ]
    assert diff_settings(old, old) == []


def test_the_state_of_a_repository_is_its_commit_and_whether_sources_changed(repo):
    state = git_state(repo)
    assert state == {"commit": git(repo, "rev-parse", "HEAD"), "dirty": False}
    assert len(state["commit"]) == 40
    (repo / "README.md").write_text("changed\n")
    (repo / "results").mkdir()
    (repo / "results" / "new.json").write_text("{}")
    assert git_state(repo)["dirty"] is False
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert git_state(repo)["dirty"] is True


def test_an_untracked_source_file_makes_the_tree_dirty(repo):
    (repo / "src" / "b.py").write_text("y = 1\n")
    assert git_state(repo)["dirty"] is True


def test_outside_a_repository_the_commit_comes_from_the_environment_or_is_unknown(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(COMMIT_ENV, raising=False)
    assert git_state(tmp_path) == {"commit": "unknown", "dirty": None}
    monkeypatch.setenv(COMMIT_ENV, "abc123")
    assert git_state(tmp_path) == {"commit": "abc123", "dirty": None}


def test_a_missing_git_program_is_the_same_as_no_repository(tmp_path, monkeypatch):
    monkeypatch.delenv(COMMIT_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert git_state(tmp_path) == {"commit": "unknown", "dirty": None}


def test_the_run_record_lists_versions_and_the_device_but_no_machine_name():
    record = run_record("cpu")
    assert record["device"] == "cpu"
    assert record["gpu"] is None or isinstance(record["gpu"], str)
    for name in ("python", "torch", "encodec", "pesq", "numpy"):
        assert record["versions"][name]
    text = json.dumps(to_jsonable(record))
    node, home = platform.node(), str(Path.home())
    assert not node or node not in text
    assert len(home) < 2 or home not in text
    assert set(record) >= {"commit", "dirty", "versions", "gpu", "cuda"}


def test_git_output_is_none_for_a_folder_that_does_not_exist():
    assert records.git_output(Path("/nonexistent-folder"), "rev-parse", "HEAD") is None
