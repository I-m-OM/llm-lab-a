"""Block commits that include an env file or something that looks like an Anthropic key."""

import subprocess
import sys
from pathlib import PurePosixPath

KEY_PREFIX = b"sk-" + b"ant-"  # split so this file does not block itself


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def problems(path: str, content: bytes) -> list[str]:
    found = []
    name = PurePosixPath(path).name.lower()
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        found.append(f"{path}: env files must not be committed")
    if KEY_PREFIX in content:
        found.append(f"{path}: contains an Anthropic key prefix")
    return found


def main() -> int:
    staged = _git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z")
    found: list[str] = []
    for path in filter(None, staged.decode("utf-8", "surrogateescape").split("\0")):
        # Check the staged version, which can differ from the file on disk.
        found += problems(path, _git("cat-file", "blob", f":{path}"))
    for problem in found:
        print(f"pre-commit blocked: {problem}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
