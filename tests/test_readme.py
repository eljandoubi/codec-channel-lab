import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from codec_channel.conditions import CONDITIONS, PLAN
from codec_channel.evaluate import EVAL_UTTERANCES
from codec_channel.evaluate import main as evaluate_main
from codec_channel.finetune import Settings
from codec_channel.finetune import main as finetune_main
from codec_channel.losses import FFT_SIZES

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def section(title):
    body = README.split(f"## {title}\n", 1)[1]
    return re.split(r"^## ", body, flags=re.M)[0]


def entry_points():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]


def test_the_sections_follow_the_outline():
    headings = re.findall(r"^## (.+)$", README, flags=re.M)
    assert headings == [
        "What is in the repo",
        "Reproduce",
        "Method notes",
        "Results",
        "Limits",
        "License",
    ]


def test_the_question_opens_the_readme():
    lines = README.splitlines()
    assert lines[0] == "# codec-channel-lab"
    assert lines[2].startswith("How well do neural speech codecs survive a damaged")
    assert lines[2].endswith("left unchanged?")


def test_the_commands_the_readme_names_are_exactly_the_entry_points():
    named = set(re.findall(r"\bchan-[a-z]+\b", README))
    assert named == set(entry_points())


def test_every_path_the_readme_names_exists():
    tokens = re.findall(r"`([\w./-]+)`", README)
    paths = [t for t in tokens if "/" in t or re.search(r"\.(py|sh|toml)$", t)]
    assert len(paths) > 15
    for token in paths:
        if token in ("data/", "models/"):
            continue
        if "/" in token:
            assert (ROOT / token).exists(), token
        else:
            found = [ROOT / token] if (ROOT / token).exists() else []
            found += [
                p
                for top in ("src", "scripts", "tests")
                for p in (ROOT / top).rglob(token)
            ]
            assert found, token


def test_the_study_commands_in_the_readme_are_the_ones_the_script_prints():
    blocks = re.findall(r"```\n(.*?)```", README, flags=re.S)
    block = next(b for b in blocks if "prepare_data.py" in b)
    printed = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_all.sh")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    commands = [line for line in printed.splitlines() if not line.startswith("#")]
    assert block.strip().splitlines() == commands


def test_the_counts_in_the_readme_match_the_code():
    pairs = sum(len(conditions) for conditions in PLAN.values())
    assert f"{len(CONDITIONS)} simulated conditions" in README
    assert f"lists the {len(PLAN)} systems" in README
    assert f"{pairs} system and condition pairs" in README
    assert f"{EVAL_UTTERANCES} utterances of 3 to 8 s" in README
    assert (
        f"FFT sizes {', '.join(map(str, FFT_SIZES[:-1]))} and {FFT_SIZES[-1]}" in README
    )


def test_the_training_settings_in_the_readme_are_the_defaults_of_the_command():
    defaults = Settings(name="", n_q=0)
    assert (defaults.steps, defaults.batch_size, defaults.seed) == (4000, 16, 0)
    assert (defaults.lr, defaults.weight_decay, defaults.warmup) == (1e-4, 0.01, 200)
    assert (defaults.final_lr_fraction, defaults.clip) == (0.1, 1.0)
    assert (defaults.val_every, defaults.val_crops, defaults.crop_seconds) == (
        500,
        64,
        1.0,
    )
    method = section("Method notes")
    for phrase in (
        "4,000 steps of 16 crops",
        "learning rate 1e-4",
        "`--lr 3e-4`",
        "weight decay 0.01",
        "warms up over 200 steps",
        "to 10 percent",
        "clipped at 1.0",
        "Every 500 steps",
        "64 fixed",
        "crops of 1.0 s",
    ):
        assert phrase in method, phrase


def test_the_limits_are_three_to_six_plain_bullets():
    bullets = [line for line in section("Limits").splitlines() if line.startswith("- ")]
    assert 3 <= len(bullets) <= 6


def test_the_license_section_says_what_the_weights_and_the_model_card_are():
    text = section("License")
    assert "Apache-2.0" in text and "MIT-licensed" in text
    assert "not redistributed" in text and "model card states no license" in text


def test_the_two_long_commands_name_mps_in_their_device_help(capsys):
    for main in (evaluate_main, finetune_main):
        with pytest.raises(SystemExit):
            main(["--help"])
        assert "mps" in capsys.readouterr().out
