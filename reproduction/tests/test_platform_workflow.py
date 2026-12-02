"""Exercise platform ownership and a sealed CPU run in an isolated Git repository."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


BRANCHES = {"v1": "main", "v2": "codex/v2-readonly", "v3": "codex/v3-joint", "platform": "feat/Platform"}
SOURCE = Path(__file__).resolve().parents[2]


def run(cwd, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([str(x) for x in args], cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    output = result.stdout.decode("utf-8", errors="replace").strip()
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {output}")
    return output


def experiment(root, action, *args):
    return json.loads(run(root, sys.executable, root / "reproduction/experiment.py", action, *args))


def check(directory):
    directory.mkdir(parents=True, exist_ok=False)
    repo = directory / "source"
    repo.mkdir()
    repro = repo / "reproduction"
    repro.mkdir()
    for name in ("experiment.py", "data_paths.py", "retention.py", "linux_launcher.py",
                 "launch_linux.ps1.in", "run_job_linux.c", "run_job.cs"):
        shutil.copyfile(SOURCE / "reproduction" / name, repro / name)
    (repo / ".gitignore").write_text("data.local.json\n__pycache__/\n", encoding="utf-8")
    (repo / "DATASETS.json").write_text('{"schema":1,"datasets":[]}\n', encoding="utf-8")
    run(repo, "git", "init", "-b", "main")
    for key, value in (("user.name", "GPU_RA CPU fixture"), ("user.email", "fixture@example.invalid"),
                       ("commit.gpgsign", "false"), ("core.hooksPath", str(directory / "no-hooks"))):
        run(repo, "git", "config", key, value)
    bases = {}
    for version, branch in BRANCHES.items():
        if version != "v1":
            run(repo, "git", "switch", "-c", branch, "main")
        (repo / "version.txt").write_text(version + "\n", encoding="utf-8")
        run(repo, "git", "add", ".")
        run(repo, "git", "commit", "-m", version)
        bases[version] = run(repo, "git", "rev-parse", "HEAD")
    data = directory / "external/bundles"
    data.mkdir(parents=True)
    for version, branch in BRANCHES.items():
        eid = "fixture-" + version
        created = experiment(repo, "new", "--version", version, "--id", eid, "--title", eid,
                             "--purpose", "Verify branch ownership", "--worktree-root", directory / "trees",
                             "--data-root", data)
        tree = Path(created["worktree"])
        descriptor = json.loads((tree / "experiments" / eid / "experiment.json").read_bytes())
        assert descriptor["base_ref"] == branch and descriptor["base_commit"] == bases[version]
        assert (tree / "version.txt").read_text().strip() == version
    tree = directory / "trees/fixture-platform"
    run(tree, "git", "add", ".")
    run(tree, "git", "commit", "-m", "Register platform fixture")
    source = run(tree, "git", "rev-parse", "HEAD")
    identity = ("--id", "fixture-platform", "--run", "cpu-001", "--data-root", data)
    payload = "from pathlib import Path; import sys; p=Path(sys.argv[1]); p.mkdir(); (p/'value.txt').write_text('42')"
    created = experiment(tree, "start", *identity, "--", Path(sys.executable).resolve(), "-c", payload, "{run_dir}")
    run(tree, "pwsh", "-NoProfile", "-File", created["execute_after_start_exits"][-1])
    assert (Path(created["output_directory"]) / "value.txt").read_bytes() == b"42"
    experiment(tree, "finish", *identity, "--verdict", "passed", "--conclusion", "CPU fixture returned 42.")
    run(tree, "git", "add", ".")
    run(tree, "git", "commit", "-m", "Seal platform fixture")
    verified = experiment(tree, "verify", *identity)
    assert verified["report_committed"] and verified["report_commit"] == run(tree, "git", "rev-parse", "HEAD")
    assert verified["code_commit"] == source
    receipt = {"version_bases": bases, "branches": BRANCHES, "verification": verified}
    (directory / "workflow-cpu-check.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    check(parser.parse_args().output.resolve())
