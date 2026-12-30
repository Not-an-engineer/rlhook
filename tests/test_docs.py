import inspect
import os
import re

import rlhook

README = open(os.path.join(os.path.dirname(__file__), "..", "README.md"), encoding="utf-8").read()


def test_every_public_member_is_documented():
    for cls in (rlhook.RLHook, rlhook.MultiAgent, rlhook.TrainingStats, rlhook.EvalResult, rlhook.TrainingRun, rlhook.RunStats, rlhook.TuneResult):
        for name, member in vars(cls).items():
            fn = getattr(member, "__func__", member)
            if not name.startswith("_") and (inspect.isfunction(fn) or isinstance(fn, property)) and name not in (
                "observation_space", "action_space", "episodes", "mean_reward", "std_reward", "mean_length", "best_reward"):  # fmt: skip
                assert inspect.getdoc(fn), f"{cls.__name__}.{name}"


def test_readme_quickstart_runs(capsys):
    code = re.findall(r"```python\n(.*?)```", README, re.S)[0]
    exec(compile(code, "README", "exec"), {"__name__": "readme"})
    assert "Position: 10" in capsys.readouterr().out


def test_readme_only_mentions_real_methods():
    for name in set(re.findall(r"\bai\.([a-z_]+)\(", README)):
        assert hasattr(rlhook.RLHook, name), name
