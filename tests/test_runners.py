"""Exercise the shell entry points against disposable checkouts."""

import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("PLUGIN_TEST_REPO", Path(__file__).resolve().parents[1]))
PROVIDERS = Path("tests/e2e/core/providers")


@pytest.mark.parametrize("standalone", [True, False])
def test_unit_runner_selects_one_file(tmp_path, standalone):
    repo = tmp_path / "repo"
    tests = repo / "tests"
    tests.mkdir(parents=True)
    for name in ("__init__.py", "lbcore.py", "plugin.yaml", "codex-lb-native", "desktop", "dashboard"):
        source = REPO / name
        if source.is_dir():
            shutil.copytree(source, repo / name)
        else:
            shutil.copy(source, repo / name)
    shutil.copy(REPO / "tests/run.sh", tests)
    cache = repo / "dashboard/__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "sentinel").touch()
    (tests / "test_unselected.py").write_text("raise AssertionError('unexpected collection')\n")

    (tmp_path / "bin").symlink_to(Path(sys.executable).parent, target_is_directory=True)
    env = {"PATH": os.environ["PATH"], "HERMES_PYTHON": f"bin/{Path(sys.executable).name}"}
    if standalone:
        probe = """
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from plugins.plugin_storage import plugin_db

def test_storage():
    for profile in ("first", "second"):
        home = Path.cwd() / profile
        os.environ["HERMES_HOME"] = str(home)
        conn = plugin_db("sample", "profile.db")
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(lambda: conn.execute("PRAGMA journal_mode").fetchone()).result() == ("wal",)
        conn.close()
        assert (home / "plugin-data/sample/profile.db").is_file()
    assert not (Path(os.environ["CODEX_LB_PLUGIN_DIR"]) / "dashboard/__pycache__/sentinel").exists()
"""
    else:
        env["HERMES_SRC"] = "checkout"
        plugins = tmp_path / "checkout/plugins"
        plugins.mkdir(parents=True)
        (plugins / "__init__.py").touch()
        (plugins / "plugin_storage.py").write_text("SOURCE = 'checkout'\n")
        probe = """
from plugins.plugin_storage import SOURCE

def test_storage():
    assert SOURCE == "checkout"
"""
    (tests / "test_selected.py").write_text(probe)
    result = subprocess.run(  # noqa: S603 - repository test runner with fixed arguments
        [tests / "run.sh", "tests/test_selected.py", "-v"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_e2e_requires_valid_checkout(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    result = subprocess.run(  # noqa: S603 - repository test runner with fixed arguments
        [REPO / "tests/e2e/run.sh"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HERMES_SRC": "checkout"},
    )
    assert result.returncode != 0
    assert list(checkout.iterdir()) == []


@pytest.mark.parametrize("exit_code", [0, 17])
def test_e2e_relative_checkout_cleanup(tmp_path, exit_code):
    checkout = tmp_path / "checkout"
    runner = checkout / "scripts/run_tests.sh"
    runner.parent.mkdir(parents=True)
    providers = checkout / PROVIDERS
    if exit_code == 0:
        providers.mkdir(parents=True)
    runner.write_text(
        "#!/bin/bash\nset -eu\n"
        '[[ "$1" == --include-integration && -f "$2" && "$3" == -v ]]\n'
        '[[ -f "${2%/*}/codex_lb_plugin_src/plugin.yaml" ]]\n'
        "[[ ! -v CODEX_LB_PLUGIN_API_KEY && ! -v HERMES_SESSION_ID ]]\n"
        f"exit {exit_code}\n"
    )
    runner.chmod(0o755)
    result = subprocess.run(  # noqa: S603 - repository test runner with fixed arguments
        [REPO / "tests/e2e/run.sh", "-v"],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HERMES_SRC": "checkout",
            "CODEX_LB_PLUGIN_API_KEY": "test-key",
            "HERMES_SESSION_ID": "test-session",
        },
    )
    assert result.returncode == exit_code
    if exit_code == 0:
        assert list(providers.iterdir()) == []
    else:
        assert not (checkout / "tests").exists()


def test_e2e_preserves_existing_staged_files(tmp_path):
    runner = tmp_path / "scripts/run_tests.sh"
    runner.parent.mkdir()
    runner.write_text("#!/bin/bash\nexit 0\n")
    runner.chmod(0o755)
    existing = tmp_path / PROVIDERS / "codex_lb_plugin_src/existing"
    existing.parent.mkdir(parents=True)
    existing.touch()
    result = subprocess.run(  # noqa: S603 - repository test runner with fixed arguments
        [REPO / "tests/e2e/run.sh"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HERMES_SRC": "."},
    )
    assert result.returncode != 0
    assert existing.exists()


def test_e2e_respects_active_checkout_lock(tmp_path):
    runner = tmp_path / "scripts/run_tests.sh"
    runner.parent.mkdir()
    runner.write_text("#!/bin/bash\nexit 0\n")
    runner.chmod(0o755)
    checkout_fd = os.open(tmp_path, os.O_RDONLY)
    try:
        fcntl.flock(checkout_fd, fcntl.LOCK_EX)
        result = subprocess.run(  # noqa: S603 - repository test runner with fixed arguments
            [REPO / "tests/e2e/run.sh"],
            cwd=tmp_path,
            env={"PATH": os.environ["PATH"], "HERMES_SRC": "."},
            timeout=5,
        )
    finally:
        os.close(checkout_fd)
    assert result.returncode != 0
    assert not (tmp_path / "tests").exists()
