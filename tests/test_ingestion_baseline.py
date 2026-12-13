import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RAW_DIR = Path(__file__).resolve().parent / "fixtures" / "raw"
EXPECTED_IDS = [101, 102, 103, 104, 107, 108]


def run_module(module: str, data_dir: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "EDI_DATA_DIR": str(data_dir)}
    return subprocess.run(
        [sys.executable, "-m", module, *args], env=env, capture_output=True, text=True
    )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    shutil.copytree(RAW_DIR, tmp_path / "raw")
    return tmp_path


@pytest.mark.parametrize("source", ["json", "jsonl"])
def test_streaming_ingestion(data_dir: Path, source: str) -> None:
    result = run_module(
        "enterprise_data_intelligence.run_ingestion", data_dir, "--source", source
    )
    assert result.returncode == 0, result.stderr
    assert "Valid: 6" in result.stdout and "Duplicates: 1" in result.stdout
    lines = (data_dir / "processed" / source / "documents.jsonl").read_text()
    ids = [json.loads(line)["id"] for line in lines.splitlines()]
    assert ids == EXPECTED_IDS


def test_batch_pipeline(data_dir: Path) -> None:
    result = run_module("enterprise_data_intelligence.main", data_dir)
    assert result.returncode == 0, result.stderr
    assert "HR: 3" in result.stdout and "Invalid: 3" in result.stdout
    documents = json.loads((data_dir / "processed" / "documents.json").read_text())
    assert [doc["id"] for doc in documents] == EXPECTED_IDS
