import importlib.util
import os

import pytest

PATH = os.path.join(os.path.dirname(__file__), "..", "tools", "set_version.py")
spec = importlib.util.spec_from_file_location("set_version", PATH)
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)


@pytest.fixture
def run(tmp_path, monkeypatch):
    file = tmp_path / "pyproject.toml"
    file.write_text('[project]\nname = "rlhook"\nversion = "0.2.2"\ndependencies = ["x>=0.2.2"]\n')
    monkeypatch.setattr(sv, "FILE", file)

    def go(*typed, taken=("0.2.1", "0.2.2", "0.0.0"), argv=()):
        typed = iter(typed)
        monkeypatch.setattr("builtins.input", lambda _: next(typed))
        monkeypatch.setattr(sv, "published", lambda: None if taken is None else list(taken))
        return sv.main(list(argv)), file.read_text()

    return go


def test_any_number(run):
    code, text = run("1.0.0")
    assert code == 0 and 'version = "1.0.0"' in text and "x>=0.2.2" in text
    assert run("99.4")[0] == 0


def test_rejects_then_accepts(run):
    code, text = run("banana", "0.2.2", "", "v0.3.0")
    assert code == 0 and '"0.3.0"' in text


def test_older_needs_confirmation(run):
    assert '"0.1.9"' in run("0.1.9", "n", "0.1.9", "y")[1]


def test_cancel_and_argument_and_offline(run):
    assert run("q")[0] == 1
    assert run(argv=["0.2.2"])[0] == 1
    assert '"2.0.0"' in run(argv=["2.0.0"])[1]
    assert run("3.0", taken=None)[0] == 0


def test_order():
    order = ["0.2.2", "0.10.0", "1.0.0.dev1", "1.0.0a1", "1.0.0rc1", "1.0.0", "1.0.0.post1", "1.0.1"]
    assert sorted(reversed(order), key=sv.key) == order
    assert sv.key("1.0") == sv.key("1.0.0")
