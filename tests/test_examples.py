import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "examples")
FILES = sorted(f for f in os.listdir(ROOT) if f.endswith(".py"))


@pytest.mark.parametrize("name", FILES)
def test_example_runs(name):
    if name.startswith("chess") and importlib.util.find_spec("chess") is None:
        pytest.skip("python-chess is not installed")
    env = {**os.environ, "STEPS": "300", "CORES": "2", "PYTHONWARNINGS": "ignore"}
    out = subprocess.run([sys.executable, os.path.abspath(os.path.join(ROOT, name))], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
