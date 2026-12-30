"""Brains saved by every earlier release still load, play the same moves and keep learning."""
import importlib.util
import json
import os
import shutil

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), "data")
spec = importlib.util.spec_from_file_location("make_brains", os.path.join(DATA, "make_brains.py"))
made = importlib.util.module_from_spec(spec)
spec.loader.exec_module(made)


@pytest.mark.skipif(int(np.__version__.split(".")[0]) < 2, reason="the stored brains were saved with NumPy 2, which NumPy 1 can't read")
@pytest.mark.parametrize("release", made.GAMES)
def test_brain_from(release):
    name = f"brain_{release.replace('.', '_')}"
    files = [f for f in os.listdir(DATA) if f.startswith(name) and f.endswith(".zip")]
    assert len(files) == (2 if release == "1.1.0" else 1)
    for f in files:
        shutil.copy(os.path.join(DATA, f), f)
    with open(os.path.join(DATA, f"{name}.json")) as f:
        expected = json.load(f)
    ai, state, situations = made.GAMES[release](name)
    for now, then in zip(made.moves(ai, state, situations), expected):
        assert now == (pytest.approx(then, abs=2e-3) if isinstance(then, dict) else then)
    ai.train(steps=128, resume=True)
    assert ai.model.num_timesteps == 512 + 128 and ai.model.policy.net_arch == [8]
