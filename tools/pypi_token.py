"""Keeps the PyPI token in the system's password store (Windows Credential Manager), not in a file.

    python tools/pypi_token.py          asks for it, the first time only
    python tools/pypi_token.py new      replaces it

Used by publish.bat. twine finds the token there by itself.
"""
import getpass
import subprocess
import sys

SITE, USER = "https://upload.pypi.org/legacy/", "__token__"


def store():
    try:
        import keyring
    except ImportError:
        print("Installing keyring, which stores the token safely...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "keyring"])
        import keyring
    return keyring


def main(argv):
    keyring = store()
    if keyring.get_password(SITE, USER) and "new" not in argv:
        return 0
    print("\nThis computer has no PyPI token saved yet.")
    print("Make one at https://pypi.org/manage/account/token/ then paste it here with a right-click. It stays invisible.")
    token = getpass.getpass("Token: ").strip()
    if not token.startswith("pypi-"):
        print("That isn't a PyPI token (they start with pypi-). Nothing was saved.")
        return 1
    keyring.set_password(SITE, USER, token)
    print("Saved. You won't be asked again on this computer.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(1)
