"""Deterministic repeats in fresh processes, qualified by capacity headroom.

Claims hold for the same GPU model, software, seeds, world count and precision only.
Production sizes, e.g. on a large GPU:

    pytest tests/gpu/test_gpu_repeat.py --repeat-task Vibe-Repose-BigCubeFloor-ImgFeat-Ext \
        --repeat-envs 4096 --repeat-steps 1000 [--render-backend optix]
"""

import json

import harness
import pytest


def _spec(gpu, mode, **extra):
    return {"task": gpu.repeat_task, "num_envs": gpu.repeat_envs, "seed": 42,
            "deterministic": True, "backend": gpu.backend, "jacobian": gpu.jacobian,
            "graphs": gpu.graphs, "mode": mode, "steps": gpu.repeat_steps,
            "iterations": gpu.ppo_iterations, **extra}


def _report(tmp_path, summaries, comparison):
    print(json.dumps({"comparison": comparison, "summaries": summaries}, indent=2))
    (tmp_path / "result.json").write_text(json.dumps(
        {"comparison": comparison, "summaries": summaries}, indent=2) + "\n")


def test_rollout_repeats_bit_for_bit_with_headroom(gpu, tmp_path):
    summaries, comparison = harness.run_workers(_spec(gpu, "rollout"), tmp_path)
    _report(tmp_path, summaries, comparison)
    problems = harness.qualify(comparison, summaries)
    assert not problems, "\n".join(problems)


def test_ppo_repeats_bit_for_bit(gpu, tmp_path):
    summaries, comparison = harness.run_workers(_spec(gpu, "ppo"), tmp_path)
    _report(tmp_path, summaries, comparison)
    assert comparison["equal"], comparison["first_difference"]


def test_benchmark_collection_learning_and_physics(gpu, tmp_path):
    """Timing only: no hashing or capacity hooks. Off unless --benchmark."""
    if not gpu.benchmark:
        pytest.skip("timing runs need --benchmark")
    summaries, _ = harness.run_workers(_spec(gpu, "benchmark",
                                             deterministic=gpu.benchmark_deterministic), tmp_path,
                                       count=1)
    _report(tmp_path, summaries, None)
    assert summaries[0]["physics_step_s"] > 0
