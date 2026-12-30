"""Writes docs/API.md from the docstrings. Run after changing a public method."""
import inspect
import re
from pathlib import Path

import rlhook

CLASSES = [rlhook.RLHook, rlhook.MultiAgent, rlhook.TrainingStats, rlhook.TrainingRun, rlhook.RunStats, rlhook.TuneResult, rlhook.EvalResult, rlhook.RewardReport, rlhook.Shaping,
           rlhook.Numbers, rlhook.Image, rlhook.Video, rlhook.Grid, rlhook.Audio]  # fmt: skip


def signature(fn):
    text = str(inspect.signature(fn)).replace("'", "")
    text = re.sub(r"\(self,? ?|\(cls,? ?", "(", text, count=1)
    return re.sub(r"typing\.", "", text)


def build():
    out = ["# API reference", "", "Generated from the docstrings by `tools/make_api_docs.py`. The README explains how it fits together.", ""]
    for cls in CLASSES:
        out += [f"## `{cls.__name__}{signature(cls)}`", "", "```text", inspect.getdoc(cls), "```", ""]
        for name, member in vars(cls).items():
            fn = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
            if name.startswith("_") or not (inspect.isfunction(fn) or isinstance(fn, property)):
                continue
            doc = inspect.getdoc(fn)
            title = f"{name}{signature(fn)}" if inspect.isfunction(fn) else f"{name} (property)"
            out += [f"### `{title}`", "", "```text", doc or "", "```", ""]
    out += ["## `register_algorithm" + signature(rlhook.register_algorithm) + "`", "", "```text", inspect.getdoc(rlhook.register_algorithm), "```", ""]
    return "\n".join(out)


if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "docs" / "API.md"
    path.write_text(build(), encoding="utf-8")
    print("Wrote", path)
