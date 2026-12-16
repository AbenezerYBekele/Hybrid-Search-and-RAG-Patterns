"""Every example and script must at least compile (the full runs need API keys and
model downloads, so they are not part of the test suite)."""

import py_compile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted([*ROOT.glob("examples/*.py"), *ROOT.glob("scripts/*.py")])


def test_scripts_found():
    assert len(SCRIPTS) >= 11


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_script_compiles_and_has_main(path):
    py_compile.compile(str(path), doraise=True)
    source = path.read_text(encoding="utf-8")
    assert "def main(" in source
    assert 'if __name__ == "__main__":' in source
