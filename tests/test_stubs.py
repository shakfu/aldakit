"""The committed extension stubs must match the built modules."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STUBGEN = ROOT / "thirdparty" / "nanobind" / "src" / "stubgen.py"


@pytest.mark.skipif(not STUBGEN.exists(), reason="nanobind submodule not checked out")
@pytest.mark.parametrize("module", ["_libremidi", "_tsf"])
def test_stub_matches_the_built_module(module, tmp_path):
    generated = tmp_path / f"{module}.pyi"
    subprocess.run(
        [
            sys.executable,
            str(STUBGEN),
            "-q",
            "-m",
            f"aldakit.{module}",
            "-o",
            str(generated),
        ],
        check=True,
    )
    committed = ROOT / "src" / "aldakit" / f"{module}.pyi"
    assert committed.read_text() == generated.read_text(), "run `make stubs`"
