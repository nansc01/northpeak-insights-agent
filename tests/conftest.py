import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from insights_agent.config import Settings  # noqa: E402
from insights_agent.index import VectorIndex  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    if not (ROOT / "data" / "northpeak.duckdb").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_data.py")], check=True)
    return replace(Settings(), backend="offline", index_dir=tmp_path_factory.mktemp("index"))


@pytest.fixture(scope="session")
def index(settings):
    return VectorIndex.build(settings)
