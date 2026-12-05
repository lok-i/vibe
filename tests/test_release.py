"""CPU-only contracts for the public model release (`lkrajan/vibe` on HF).

  1. the bundled manifest names only REGISTERED tasks, at the tree layout the HF
     repo mirrors (`<task-id>/checkpoint.pt`);
  2. `play --agent` offers orcs's choices UNION vibe's — the play patch stacks on
     orcs's, and a respelled Literal once dropped `release` for every task;
  3. `--agent release` ROUTES by manifest: a vibe task to vibe's, anything else to
     orcs's handler, and a named checkpoint beside it is refused;
  4. `export-agent --release` routes the same way, and the exporter imports
     without onnxruntime (only its check/viewer need it);
  5. a released play files its clips under `videos/<task>/release/`, never in the
     download cache, and `--agent initial` refuses a named checkpoint.

The downloader itself (verified, atomic, cached) is orcs's and tested there; here,
only that vibe's cache is vibe's. No network, no checkpoint.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import sys
from dataclasses import dataclass
from typing import Literal, get_args, get_type_hints

import mjlab.scripts.play as play
import orcs.release
import pytest
from mjlab.tasks.registry import list_tasks

import vibe  # noqa: F401 — register tasks, apply the play patch
from vibe import release
from vibe.core.paths import VIBE_ROOT
from vibe.viz import session


def test_manifest_contract():
    manifest = release.release_manifest()
    assert (manifest["repo_id"], manifest["revision"]) == ("lkrajan/vibe", "v0.1.0")
    assert set(manifest["models"]) <= set(list_tasks())
    for task_id, model in manifest["models"].items():
        ckpt = model["checkpoint"]
        assert ckpt["path"] == f"{task_id}/checkpoint.pt"
        assert ckpt["size_bytes"] > 0 and len(ckpt["sha256"]) == 64


def test_manifest_mocke_matches_lock():
    # mocke carries the obs/action contract the SONIC base is bit-coupled to: a
    # lock bump there is a re-validation, not a chore. Other rows are lineage.
    lock = json.loads((VIBE_ROOT / "deps.lock").read_text())
    compat = release.release_manifest()["compatibility"]
    assert set(compat) <= set(lock)
    assert compat["mocke"] == lock["mocke"]["sha"]


def test_play_agent_choices_are_the_union():
    hint = get_type_hints(play.PlayConfig)["agent"]
    assert {"auto", "zero", "random", "trained", "initial", "release"} <= set(get_args(hint))
    assert play.PlayConfig().agent == "auto"


@pytest.mark.parametrize("requested,checkpoint,task,expected", [
    ("initial", None, "Vibe-Uolm-ImgFeat-Ext", "initial"),
    ("auto", None, "Vibe-Uolm-ImgFeat-Ext", "initial"),
    ("auto", "actor.pt", "Vibe-Uolm-ImgFeat-Ext", "trained"),
    ("trained", "actor.pt", "Vibe-Uolm-ImgFeat-Ext", "trained"),
    ("parent_only", None, "Vibe-Uolm-ImgFeat-Ext", "parent_only"),
    ("release", None, "Orcs-Uolm-AdaptSonic", "release"),
])
def test_play_delegates_parent_options_and_keeps_recording_context(
    monkeypatch, requested, checkpoint, task, expected,
):
    from vibe.core import _mjlab_compat

    @dataclass(frozen=True)
    class ParentConfig(play.PlayConfig):
        agent: Literal["zero", "random", "trained", "initial", "release", "parent_only"] = "trained"
        parent_option: int = 17

    calls = []

    def parent_run(task_id, cfg):
        calls.append((task_id, cfg))
        return "parent-result"

    monkeypatch.setattr(play, "PlayConfig", ParentConfig)
    monkeypatch.setattr(play, "run_play", parent_run)
    monkeypatch.setattr(play, "_vibe_init_agent", False)
    monkeypatch.setattr(play, "_vibe_play_ctx", None, raising=False)
    _mjlab_compat._patch_play_init_agent()
    choices = get_args(get_type_hints(play.PlayConfig)["agent"])
    assert {"auto", "parent_only", "initial", "release", "trained", "zero", "random"} <= set(choices)
    cfg = play.PlayConfig(agent=requested, checkpoint_file=checkpoint, parent_option=23)
    assert play.run_play(task, cfg) == "parent-result"
    assert len(calls) == 1
    routed_task, routed_cfg = calls[0]
    assert (routed_task, routed_cfg.agent, routed_cfg.parent_option) == (task, expected, 23)
    assert routed_cfg.checkpoint_file == checkpoint
    assert play._vibe_play_ctx == (task, routed_cfg, expected)
    assert cfg.agent == requested


class _Routed(Exception):
    pass


def _raise(tag):
    def f(task_id, **_):
        raise _Routed(tag, task_id)
    return f


@pytest.mark.parametrize("task_id, owner", [
    ("Vibe-Dodge-ConeFast-ImgFeat-Ext", "vibe"),
    ("Orcs-Dodge-AdaptSonic", "orcs"),
])
def test_release_routes_by_manifest(monkeypatch, task_id, owner):
    monkeypatch.setattr(release, "ensure_released_model", _raise("vibe"))
    monkeypatch.setattr(orcs.release, "ensure_released_model", _raise("orcs"))
    with pytest.raises(_Routed) as exc:
        play.run_play(task_id, play.PlayConfig(agent="release"))
    assert exc.value.args == (owner, task_id)


def test_release_refuses_a_named_checkpoint(monkeypatch):
    monkeypatch.setattr(release, "ensure_released_model", _raise("vibe"))
    cfg = play.PlayConfig(agent="release", checkpoint_file="x.pt")
    with pytest.raises(ValueError, match="--checkpoint-file"):
        play.run_play("Vibe-Dodge-ConeFast-ImgFeat-Ext", cfg)


def test_initial_refuses_a_named_checkpoint():
    cfg = play.PlayConfig(agent="initial", checkpoint_file="x.pt")
    with pytest.raises(ValueError, match="--agent initial loads no checkpoint"):
        play.run_play("Vibe-Dodge-ConeFast-ImgFeat-Ext", cfg)


@pytest.mark.parametrize("agent, ckpt, out", [
    ("release", "/cache/vibe/v0.1.0/T/checkpoint.pt", "videos/T/release"),
    ("trained", "/runs/r/model_9.pt", "/runs/r/videos/model_9"),
    ("initial", None, "videos/T/initial"),
])
def test_clips_are_filed_by_agent(monkeypatch, agent, ckpt, out):
    monkeypatch.delenv("VIBE_REC_DIR", raising=False)
    ctx = ("T", play.PlayConfig(agent="trained", checkpoint_file=ckpt), agent)
    monkeypatch.setattr(play, "_vibe_play_ctx", ctx, raising=False)
    assert str(session.resolve_out_root()[0]) == out


def test_cache_is_vibes(tmp_path, monkeypatch):
    payload = b"released model"
    manifest = {"schema": "vibe.release.v1", "repo_id": "example/vibe", "revision": "test",
                "models": {"Vibe-Test": {"checkpoint": {
                    "path": "Vibe-Test/checkpoint.pt", "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest()}}}}
    monkeypatch.setenv("VIBE_RELEASE_ROOT", str(tmp_path))
    monkeypatch.setattr(orcs.release, "release_manifest", lambda *_: manifest)
    monkeypatch.setattr(orcs.release.urllib.request, "urlopen",
                        lambda *_a, **_k: io.BytesIO(payload))
    path = release.ensure_released_model("Vibe-Test")
    assert path == tmp_path / "test" / "Vibe-Test" / "checkpoint.pt"
    assert path.read_bytes() == payload


def _exporter(monkeypatch):
    """A fresh import of the exporter with onnxruntime unimportable."""
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    for name in ("vibe.export.agent.export_onnx", "vibe.export.agent.onnx_agent"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("vibe.export.agent.export_onnx")


def test_exporter_imports_without_onnxruntime(monkeypatch):
    ex = _exporter(monkeypatch)
    with pytest.raises(SystemExit, match="sync_deps.sh --deploy"):
        ex._onnx_agent()


@pytest.mark.parametrize("task_id, owner", [
    ("Vibe-Dodge-ConeFast-ImgFeat-Ext", "vibe"),
    ("Orcs-Dodge-AdaptSonic", "orcs"),
])
def test_export_release_routes_by_manifest(monkeypatch, task_id, owner):
    ex = _exporter(monkeypatch)
    monkeypatch.setattr(release, "ensure_released_model", _raise("vibe"))
    monkeypatch.setattr(orcs.release, "ensure_released_model", _raise("orcs"))
    with pytest.raises(_Routed) as exc:
        ex._resolve_checkpoint(ex.ExportConfig(release=True), task_id, "exp")
    assert exc.value.args == (owner, task_id)


def test_export_release_refuses_a_named_checkpoint(monkeypatch):
    ex = _exporter(monkeypatch)
    cfg = ex.ExportConfig(release=True, checkpoint_file="x.pt")
    with pytest.raises(ValueError, match="--release cannot be combined"):
        ex._resolve_checkpoint(cfg, "Vibe-Dodge-ConeFast-ImgFeat-Ext", "exp")


def test_evaluate_release_routes_vibe_release_and_renderer(monkeypatch):
    from mjlab.tasks.registry import load_env_cfg

    from vibe import release

    seen = {}
    monkeypatch.setattr(release._evaluate, "main",
                        lambda argv, package, configure: seen.update(
                            argv=argv, package=package, configure=configure))
    release.evaluate_release(["Vibe-Uolm-ImgFeat-Ext", "--render-backend", "optix",
                              "--num-envs", "256"])
    assert seen["package"] == "vibe"
    assert seen["argv"] == ["Vibe-Uolm-ImgFeat-Ext", "--num-envs", "256"]
    cfg = load_env_cfg("Vibe-Uolm-ImgFeat-Ext", play=True)
    seen["configure"](cfg)
    assert cfg.render_backend == "optix"
    release.evaluate_release(["--num-envs", "256"])
    assert seen["configure"] is None


def test_packaged_reference_covers_every_released_actor():
    """vibe-evaluate-release's default: v0.1.3 stack, Warp, 256 worlds x 3 seeds x 5 runs."""
    import json
    from importlib.resources import files

    from orcs.cli.evaluate_release import evaluation_protocol

    from vibe import release

    reference = json.loads(files("vibe").joinpath("release_returns.json").read_text())
    manifest = release.release_manifest()
    assert reference["status"] == "passed"
    assert reference["release"] == manifest["revision"]
    assert set(reference["tasks"]) == set(manifest["models"])
    assert reference["protocol"] == evaluation_protocol(256)
    for task in reference["tasks"].values():
        assert len(task["summary"]["run_means"]) == 5
