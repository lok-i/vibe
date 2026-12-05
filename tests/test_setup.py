"""Static setup contracts: no network, installs, or environment mutation."""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "scripts/setup"


def test_setup_scripts_parse() -> None:
    for name in (
        "_common.sh",
        "sync_deps.sh",
        "sync_data.sh",
        "download_released_models.sh",
    ):
        subprocess.run(["bash", "-n", str(SETUP / name)], check=True)


def test_simulator_sources_and_manifests_agree() -> None:
    lock = json.loads((REPO / "deps.lock").read_text())
    for name in ("orcs", "mjlab", "mujoco_warp", "rsl_rl"):
        assert len(lock[name]["sha"]) == 40
        assert lock[name]["pip_install"] is True
        assert not lock[name].get("pip_no_deps"), "Dependencies must co-resolve"
    assert lock["mjlab"]["patches"]
    manifests = [tomllib.loads((root / "pyproject.toml").read_text())["project"]
                 for root in (REPO, REPO / "dependencies/orcs")]
    requirements = [{r.name: r for r in map(Requirement, m["dependencies"])}
                    for m in manifests]
    for name in ("mjlab", "mujoco-core", "mujoco-warp", "warp-lang"):
        # ViBe owns exact selections; ORCS declares the API range it accepts.
        selected, = requirements[0][name].specifier
        assert selected.operator == "=="
        assert selected.version in requirements[1][name].specifier
    constraints = set((REPO / "requirements.lock").read_text().splitlines())
    for requirement in manifests[0]["dependencies"]:
        if "==" in requirement and not requirement.startswith(("mjlab==", "mujoco-warp==")):
            assert requirement.replace("[rendering]", "") in constraints


def test_vibe_installs_orcs_grail_staging_dependency() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert "joblib" in project["dependencies"]


def test_viewer_pin_keeps_one_mujoco() -> None:
    """The viewer pin must match the single installed MuJoCo distribution."""
    import mujoco
    import pytest

    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    pins = {r.name: r.specifier for r in map(Requirement, project["dependencies"])}
    assert metadata.version("mjviser") in pins["mjviser"]
    assert mujoco.__version__ in pins["mujoco-core"]
    with pytest.raises(metadata.PackageNotFoundError):
        metadata.distribution("mujoco")


def test_sync_rejects_an_unrelated_active_environment(tmp_path) -> None:
    other = tmp_path / "other-env"
    other.mkdir()
    sentinel = other / "pyvenv.cfg"
    sentinel.write_text("unrelated environment\n")
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(other)
    result = subprocess.run(
        ["bash", str(SETUP / "sync_deps.sh")],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "another environment is active" in result.stdout
    assert "[ FETCH" not in result.stdout and "[ENV] installer" not in result.stdout
    assert sentinel.read_text() == "unrelated environment\n"


def test_vibe_does_not_run_orcs_top_level_sync_scripts() -> None:
    data = (SETUP / "sync_data.sh").read_text()
    deps = (SETUP / "sync_deps.sh").read_text()

    assert "orcs/scripts/setup/sync_deps.sh" not in deps + data
    assert "orcs/scripts/setup/sync_data.sh" not in deps + data
    assert "orcs/scripts/setup/sync_dependencies.sh" not in deps + data


def test_data_staging_resolves_without_mjlab_or_task_registration() -> None:
    """Sparse LFS staging must work on a pointer-only checkout: metadata only."""
    import sys

    code = (
        "import runpy, sys; sys.argv = ['paths.py', '--lfs-include']; "
        "runpy.run_path('src/vibe/core/paths.py', run_name='__main__'); "
        "heavy = sorted(m for m in sys.modules "
        "if m.split('.')[0] == 'mjlab' or m.startswith('vibe.tasks')); "
        "assert not heavy, heavy"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    globs = [line.split(" ", 1)[1] for line in result.stdout.splitlines()
             if line.startswith("include ")]
    assert globs and all(g.endswith("*.npz") for g in globs)
