"""Shared ORCS integration remains intact when ViBe extends the entry points."""

import importlib
import subprocess
import sys

import mjlab  # noqa: F401 -- discover ORCS before inspecting the shared scripts
import mujoco
import pytest
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp.commands import MotionCommandCfg


@pytest.mark.parametrize("module", ["mjlab.scripts.train", "mjlab.scripts.play"])
def test_tracking_gate_keeps_single_file_tasks_and_excludes_multiclip(module):
    script = importlib.import_module(module)
    single_file = MotionCommandCfg(
        entity_name="robot", motion_file="unused.npz", anchor_body_name="pelvis",
        body_names=("pelvis",), resampling_time_range=(1.0, 1.0),
    )
    assert isinstance(single_file, script.MotionCommandCfg)
    seen = set()
    for task in list_tasks():
        if not task.startswith(("Vibe-", "Orcs-")):
            continue
        motion = load_env_cfg(task).commands.get("motion")
        if isinstance(motion, MotionCommandCfg):
            assert not isinstance(motion, script.MotionCommandCfg), task
            seen.add(task.split("-")[1])
    assert {"Repose", "Uolm", "Dodge", "PerLoco"} <= seen


def test_shared_warning_filter_preserves_other_warnings(capsys):
    callback = mujoco.get_mju_user_warning()
    assert callable(callback)
    callback("mesh_support could not find support vertex")
    assert capsys.readouterr().out == ""
    callback("test: unrelated MuJoCo warning")
    assert "test: unrelated MuJoCo warning" in capsys.readouterr().out


@pytest.mark.parametrize("imports", ["import mjlab; import vibe", "import vibe; import mjlab"])
def test_fresh_discovery_and_legacy_imports_do_not_register_twice(imports):
    code = imports + """
import importlib
from typing import get_args, get_type_hints
from mjlab.tasks.registry import list_tasks
from vibe.core import _mjlab_compat
from vibe.tasks import dodge, perloco, repose, uolm

before = list_tasks()
assert before and len(before) == len(set(before))
for family in (dodge, perloco, repose, uolm):
    assert not family.config.g1.SKIP_REASON, family.config.g1.SKIP_REASON
    name = family.__name__
    assert importlib.import_module(name.replace('vibe.tasks.', 'vibe.')) is family
play = importlib.import_module('mjlab.scripts.play')
assert play.PlayConfig().agent == 'auto'
assert {'auto', 'initial', 'release', 'trained', 'zero', 'random'} <= set(get_args(get_type_hints(play.PlayConfig)['agent']))
from vibe.viz import AttnViserPlayViewer
assert play.ViserPlayViewer is AttnViserPlayViewer
entry = play.run_play
_mjlab_compat.apply()
_mjlab_compat.apply()
assert play.run_play is entry
assert list_tasks() == before
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["VIBE_RENDER_BACKEND", "VIBE_NCCDMAX", "VIBE_AMP"])
def test_retired_variables_fail_at_every_entry_point(monkeypatch, name):
    """Set: each entry point refuses before GPU work. Empty or unset: no effect."""
    import mjlab.scripts.play as play
    import mjlab.scripts.train as train

    from vibe.core.paths import reject_retired_variables
    from vibe.export.agent.export_onnx import ExportConfig, run_export

    monkeypatch.setenv(name, "")
    reject_retired_variables()
    monkeypatch.setenv(name, "1")
    for call in (lambda: play.run_play("Vibe-Uolm-ImgFeat-Ext", play.PlayConfig()),
                 lambda: train.run_train("Vibe-Uolm-ImgFeat-Ext", None),
                 lambda: run_export("Vibe-Uolm-ImgFeat-Ext", ExportConfig())):
        with pytest.raises(RuntimeError, match=name):
            call()


def test_ccd_cap_is_orcs_only():
    """ViBe no longer wraps put_data: --env.sim.nccdmax, then ORCS_NCCDMAX, decide."""
    import mujoco_warp as mjwarp

    assert getattr(mjwarp.put_data, "_orcs_nccdmax", False)
    assert not hasattr(mjwarp.put_data, "_vibe_nccdmax")
