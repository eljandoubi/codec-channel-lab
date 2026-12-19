import argparse
import importlib
import importlib.util
import json
import shlex
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_all.sh"
RESULT_FILES = [
    "alignment.json",
    "cost.json",
    "eval_enc3-ft.json",
    "eval_enc3-ftclean.json",
    "eval_enc3-repeat.json",
    "eval_input.json",
    "finetune_ft_nq4.json",
    "finetune_ftclean_nq4.json",
    "loss_curves.png",
    "pareto.png",
    "spectrograms.png",
    "tables.md",
]


class Parsed(Exception):
    """Raised after a command line was accepted by its argument parser."""


def run_script(*args):
    done = subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, check=True
    )
    return done.stdout


def commands(output, prefix=""):
    lines = [line for line in output.splitlines() if line.startswith(prefix)]
    return [shlex.split(line[len(prefix) :]) for line in lines if line.strip()]


def entry_points():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return pyproject["project"]["scripts"]


def resolve(tokens):
    """The main function a command line calls, and its arguments."""
    scripts = entry_points()
    if tokens[0] in scripts:
        module, function = scripts[tokens[0]].split(":")
        return getattr(importlib.import_module(module), function), tokens[1:]
    assert tokens[0] == "python", tokens
    path = ROOT / tokens[1]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main, tokens[2:]


@pytest.fixture
def parse_only(monkeypatch):
    real = argparse.ArgumentParser.parse_args

    def check(self, args=None, namespace=None):
        real(self, args, namespace)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", check)


def test_the_study_listing_has_only_commands_their_parsers_accept(parse_only):
    listed = commands(run_script(), "")
    listed = [c for c in listed if not c[0].startswith("#")]
    assert [c[0] for c in listed].count("chan-finetune") == 4
    assert {c[0] for c in listed if c[0].startswith("chan-")} == set(entry_points())
    for tokens in listed:
        function, args = resolve(tokens)
        with pytest.raises(Parsed):
            function(args)


def test_the_listing_orders_the_fine_tunes_before_the_evaluation_that_needs_them():
    listed = commands(run_script())
    flat = [" ".join(c) for c in listed if not c[0].startswith("#")]
    first_ft = next(i for i, c in enumerate(flat) if c.startswith("chan-finetune"))
    ft_eval = next(i for i, c in enumerate(flat) if "enc3-ft" in c and "chan-eval" in c)
    assert flat[0].startswith("python scripts/prepare_data.py")
    assert flat[1].startswith("python scripts/prepare_data.py")
    assert flat[2].startswith("python scripts/audit_split.py")
    assert first_ft < ft_eval
    assert flat[-2].startswith("chan-report") and flat[-1].startswith("chan-figures")


def test_the_study_listing_does_not_run_anything(tmp_path):
    subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, capture_output=True, check=True)
    assert list(tmp_path.iterdir()) == []


def test_the_quick_commands_are_accepted_by_their_parsers_in_a_dry_run(
    parse_only, tmp_path
):
    listed = commands(run_script("--quick", "--dry-run", str(tmp_path)), "+ ")
    assert len(listed) == 9
    for tokens in listed:
        function, args = resolve(tokens)
        with pytest.raises(Parsed):
            function(args)
    assert list(tmp_path.iterdir()) == []


def test_the_quick_pipeline_runs_every_command_and_ties_the_files_together(
    tmp_path,
):
    for tokens in commands(run_script("--quick", "--dry-run", str(tmp_path)), "+ "):
        function, args = resolve(tokens)
        code = function(args)
        assert code in (0, None), tokens
    results = tmp_path / "results"
    assert sorted(p.name for p in results.iterdir()) == RESULT_FILES
    ft = json.loads((results / "finetune_ft_nq4.json").read_text())
    control = json.loads((results / "finetune_ftclean_nq4.json").read_text())
    assert ft["damage"] == "mixture" and control["damage"] == "none"
    assert ft["crops_sha256"] == control["crops_sha256"]
    ev = {
        s: json.loads((results / f"eval_{s}.json").read_text())
        for s in ("input", "enc3-repeat", "enc3-ft", "enc3-ftclean")
    }
    assert list(ev["input"]["conditions"]) == ["clean", "white10"]
    planned = {
        "enc3-repeat": ["clean", "loss20", "white10"],
        "enc3-ft": ["clean", "loss20", "white10"],
        "enc3-ftclean": ["clean", "loss20"],
    }
    for system, conditions in planned.items():
        assert list(ev[system]["conditions"]) == conditions
        assert ev[system]["settings"]["weights"] == "random"
    assert ev["enc3-ft"]["settings"]["decoder_sha256"] == ft["decoder_sha256"]
    assert ev["enc3-ftclean"]["settings"]["decoder_sha256"] == control["decoder_sha256"]
    text = (results / "tables.md").read_text()
    assert "random-weight model" in text.split("## 1.")[0]
    assert "another decoder" not in text
    block = text.split("enc3-ft, PESQ")[1].split("enc3-ft, STOI")[0]
    cells = next(
        [c.strip() for c in line.strip("|").split("|")]
        for line in block.splitlines()
        if line.startswith("| loss20")
    )
    assert cells[1] != "not run" and cells[3] != "not run"
    assert cells[2] == "not run" and cells[4] == "2"
    for name in ("loss_curves.png", "pareto.png", "spectrograms.png"):
        assert (results / name).stat().st_size < 300_000
