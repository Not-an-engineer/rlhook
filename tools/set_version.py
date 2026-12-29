"""Asks which version to release and writes it to pyproject.toml. Used by publish.bat."""
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "pyproject.toml"
LINE = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.M)
VALID = re.compile(r"\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?")


def key(version):
    """Sortable form: 1.0.0rc1 < 1.0.0 < 1.0.0.post1 < 1.0.1."""
    numbers = [int(n) for n in re.match(r"\d+(\.\d+)*", version).group().split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    pre = re.search(r"(a|b|rc)(\d+)", version)
    post = re.search(r"\.post(\d+)", version)
    dev = re.search(r"\.dev(\d+)", version)
    stage = ("abr".index(pre.group(1)[0]), int(pre.group(2))) if pre else (3, 0) if not dev or post else (-1, 0)
    return numbers, stage, int(post.group(1)) if post else -1, int(dev.group(1)) if dev else 10**9


def published():
    """Every version ever uploaded; PyPI never lets one be reused, even after deleting it."""
    try:
        with urllib.request.urlopen("https://pypi.org/pypi/rlhook/json", timeout=15) as r:
            return list(json.load(r)["releases"])
    except urllib.error.HTTPError as e:
        return [] if e.code == 404 else None
    except OSError:
        return None


def problem(version, taken):
    if not VALID.fullmatch(version):
        return f"'{version}' isn't a valid version. Use numbers and dots, like 1.0.0"
    if any(key(version) == key(t) for t in taken or []):
        return f"{version} is already on PyPI, and a version can't be uploaded twice."
    return None


def main(argv):
    text = FILE.read_text(encoding="utf-8")
    local = LINE.search(text).group(2)
    taken = published()
    latest = max(taken, key=key) if taken else None
    print(f"\nIn this folder: {local}")
    print(f"Newest on PyPI: {latest or 'unknown (could not reach PyPI)' if taken is None else latest or 'none'}")
    version = argv[0].strip() if argv else None
    while True:
        if version is None:
            version = input(f"\nVersion to release (press Enter for {local}, or type Q to cancel): ").strip() or local
        if version.lower() == "q":
            print("Cancelled.")
            return 1
        version = version.lstrip("vV")
        wrong = problem(version, taken)
        if not wrong and latest and key(version) < key(latest):
            answer = input(f"{version} is older than {latest}, so 'pip install rlhook' won't pick it. Use it anyway? (Y/N): ")
            wrong = None if answer.strip().lower() == "y" else "Pick another one."
        if not wrong:
            break
        print(wrong)
        if argv:
            return 1
        version = None
    if version != local:
        with open(FILE, "w", encoding="utf-8", newline="") as f:
            f.write(LINE.sub(lambda m: m[1] + version + m[3], text, count=1))
    print(f"Releasing version {version}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(1)
