import json
import re
from pathlib import Path

from codec_channel.conditions import PLAN

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
RESULTS = ROOT / "results"
RUNS = ("ft_nq4", "ftclean_nq4", "ft_nq2", "ftclean_nq2")


def results_section():
    body = README.split("## Results\n", 1)[1]
    return re.split(r"^## ", body, flags=re.M)[0]


def read(name):
    return json.loads((RESULTS / name).read_text())


def test_every_table_row_of_the_results_section_is_a_row_of_tables_md():
    rows = [line for line in results_section().splitlines() if line.startswith("|")]
    tables = set((RESULTS / "tables.md").read_text().splitlines())
    assert len(rows) > 60
    assert [row for row in rows if row not in tables] == []


def test_the_result_files_cover_the_whole_plan_on_one_evaluation_set():
    found = set()
    for system, conditions in PLAN.items():
        settings = read(f"eval_{system}.json")["settings"]
        payload = read(f"eval_{system}.json")
        assert set(payload["conditions"]) == set(conditions), system
        found.add(
            (
                settings["eval_ids_sha256"],
                settings["n_utterances"],
                settings["n_speakers"],
                settings["weights_sha256"],
            )
        )
    assert len(found) == 1
    _, n_utterances, n_speakers, _ = found.pop()
    assert (n_utterances, n_speakers) == (60, 30)


def test_the_figures_the_readme_shows_exist_and_stay_small():
    names = re.findall(r"\(results/([\w.-]+\.png)\)", results_section())
    assert sorted(names) == ["loss_curves.png", "pareto.png", "spectrograms.png"]
    for name in names:
        assert 0 < (RESULTS / name).stat().st_size < 300_000


def test_the_validation_losses_the_readme_quotes_are_those_of_the_training_files():
    text = results_section()
    for rate in ("nq2", "nq4"):
        start = {
            read(f"finetune_{run}_{rate}.json")["validation"]["curve"][0]["loss"]
            for run in ("ft", "ftclean")
        }
        assert len(start) == 1 and f"{start.pop():.3f}" in text, rate
    for run in RUNS:
        payload = read(f"finetune_{run}.json")
        assert f"{payload['validation']['best_loss']:.3f}" in text, run
    for rate in ("1e-4", "3e-4"):
        trial = read(f"lr_trials/finetune_lr_{rate}.json")
        assert f"{trial['validation']['best_loss']:.3f}" in text, rate


def test_the_control_and_the_fine_tune_trained_on_the_same_crops_and_settings():
    for rate in ("nq2", "nq4"):
        ft = read(f"finetune_ft_{rate}.json")
        control = read(f"finetune_ftclean_{rate}.json")
        assert ft["crops_sha256"] == control["crops_sha256"]
        assert ft["settings"]["lr"] == control["settings"]["lr"] == 3e-4
        assert ft["steps_done"] == control["steps_done"] == 4000
