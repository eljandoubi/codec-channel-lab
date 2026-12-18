import importlib.util
from pathlib import Path

import pytest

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
def smoke_root(tmp_path_factory, smoke_script):
    return smoke_script.make_tree(tmp_path_factory.mktemp("librispeech"))
