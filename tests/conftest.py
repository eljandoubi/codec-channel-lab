import importlib.util
from pathlib import Path

import numpy as np
import pytest

from codec_channel.codecs import random_encodec
from codec_channel.data import SUBSETS, build_manifest
from codec_channel.synthetic import voice_like
from finetune_helpers import run, tiny

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def smoke_script():
    return load_script("smoke_data")


@pytest.fixture(scope="session")
def audit_script():
    return load_script("audit_split")


@pytest.fixture(scope="session")
def prepare_script():
    return load_script("prepare_data")


@pytest.fixture(scope="session")
def alignment_script():
    return load_script("check_alignment")


@pytest.fixture(scope="session")
def smoke_root(tmp_path_factory, smoke_script):
    return smoke_script.make_tree(tmp_path_factory.mktemp("librispeech"))


@pytest.fixture(scope="session")
def manifests(smoke_root):
    return {subset: build_manifest(smoke_root, subset) for subset in SUBSETS}


@pytest.fixture(scope="session")
def encodec_model():
    return random_encodec(seed=0)


@pytest.fixture(scope="session")
def utterance():
    return voice_like(2 * 16000, np.random.default_rng(100))


@pytest.fixture(scope="session")
def runs(tmp_path_factory, smoke_root, encodec_model):
    """A fine-tune and its control, six steps each, on the synthetic tree."""
    folder = tmp_path_factory.mktemp("runs")
    return {
        "folder": folder,
        "ft": run(folder, tiny("ft"), encodec_model, smoke_root),
        "ftclean": run(
            folder, tiny("ftclean", damage="none"), encodec_model, smoke_root
        ),
    }
