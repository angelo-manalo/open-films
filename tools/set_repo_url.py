"""Points the links to llms.txt at a GitHub repository, for the first push or for a fork.

    python tools/set_repo_url.py <owner>/<repo>

Rewrites every https://raw.githubusercontent.com/<owner>/<repo>/main/... address and every
https://github.com/<owner>/<repo> clone address in README.md and llms.txt.
Safe to run again with another name.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ("README.md", "llms.txt")
RAW = re.compile(r"https://raw\.githubusercontent\.com/[^/\s]+/[^/\s]+/main/")
CLONE = re.compile(r"https://github\.com/[^/\s`]+/[^/\s`]+?(?=[\s`]|\.git\b|$)")
NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}")


def main():
    if len(sys.argv) != 2 or not NAME.fullmatch(sys.argv[1]):
        print("usage: python tools/set_repo_url.py <owner>/<repo>   (a GitHub user or organisation, a slash, a repository name)")
        return 2
    to = f"https://raw.githubusercontent.com/{sys.argv[1]}/main/"
    changed = 0
    for name in FILES:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        new, n = RAW.subn(to, text)
        new, m = CLONE.subn(f"https://github.com/{sys.argv[1]}", new)
        n += m
        if new != text:
            path.write_text(new, encoding="utf-8", newline="\n")
        changed += n
        print(f"{name}: {n} address(es) now point at {sys.argv[1]}")
    if not changed:
        print("no repository address found to change")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
