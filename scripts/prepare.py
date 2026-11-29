"""Prepare the pinned llama.cpp checkout and verify its patched source tree."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
COMMIT = "b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9"
PATCH = Path(__file__).resolve().parents[1] / "patches" / "llama-cuda.patch"


def git(directory, *args, capture=False, env=None):
    return subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-C", str(directory), *args],
        check=True, stdout=subprocess.PIPE if capture else None, text=True, env=env,
    ).stdout


def verify(directory):
    if git(directory, "rev-parse", "HEAD", capture=True).strip() != COMMIT:
        raise ValueError("Unexpected llama.cpp commit")
    with tempfile.TemporaryDirectory() as tmp:
        index = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "expected.index"))
        git(directory, "read-tree", COMMIT, env=index)
        git(directory, "apply", "--cached", "--whitespace=nowarn", str(PATCH), env=index)
        expected = git(directory, "write-tree", capture=True, env=index).strip()
    if git(directory, "write-tree", capture=True).strip() != expected:
        raise ValueError("The dependency differs from the current project patch. Use a fresh build directory.")
    git(directory, "diff", "--quiet")
    if git(directory, "ls-files", "--others", "--exclude=__pycache__/", capture=True).strip():
        raise ValueError("Unexpected files in the dependency checkout")


def prepare(destination, repository):
    if destination.exists():
        verify(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        tree = Path(tmp) / "llama.cpp"
        tree.mkdir()
        git(tree, "init", "--quiet")
        git(tree, "fetch", "--no-tags", "--depth=1", repository, COMMIT)
        git(tree, "checkout", "--quiet", "--detach", COMMIT)
        git(tree, "apply", "--index", "--whitespace=nowarn", str(PATCH))
        verify(tree)
        os.rename(tree, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--repository", default=UPSTREAM, help="Optional local Git mirror containing the pinned commit")
    args = parser.parse_args()
    prepare(args.destination.resolve(), args.repository)
