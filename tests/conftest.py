import stat
import sys
from pathlib import Path

import pytest

MOCK = Path(__file__).with_name("_mock_su2.py")


@pytest.fixture
def mock_su2(tmp_path_factory):
    """Path of an executable that behaves as SU2_CFD, per MOCK_SU2_MODE."""
    exe = tmp_path_factory.mktemp("bin") / "SU2_CFD"
    exe.write_text(f"#!{sys.executable}\n" + MOCK.read_text())
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe)
