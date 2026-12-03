"""Warp and OptiX agree on real scenes: camera frames and height scans. Needs OptiX.

    pytest tests/gpu/test_gpu_backend_parity.py --render-backend optix [--parity-envs 4096]
"""

import gc

import harness
import pytest
import torch

TASKS = (
    "Vibe-Repose-BigCubeFloor-ImgFeat-Ext",
    "Vibe-Uolm-ImgFeat-Ext",
    "Vibe-Dodge-ConeFast-ImgFeat-Ext",
    "Vibe-PerLoco-Grail-ImgFeat-Ext",
    "Vibe-PerLoco-OmRe-ImgFeat-Ext",
)


def _capture(task: str, backend: str, num_envs: int, jacobian: str) -> dict:
    env = harness.build_env(task, play=True, num_envs=num_envs, backend=backend,
                            deterministic=True, jacobian=jacobian)
    try:
        env.reset()
        zero = torch.zeros((num_envs, env.action_manager.total_action_dim), device="cuda:0")
        for _ in range(4):
            env.step(zero)
        return {
            "qpos": env.sim.data.qpos[:].clone(),
            "rgb": env.scene["head_cam"].data.rgb.clone(),
            "scans": [s.data.distances.clone() for s in env.scene.sensor_context.raycast_sensors],
        }
    finally:
        env.close()
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("task", TASKS)
def test_warp_and_optix_agree_on_real_scenes(gpu, task):
    if gpu.backend != "optix":
        pytest.skip("parity compares against OptiX: pass --render-backend optix")
    warp, optix = (_capture(task, b, gpu.parity_envs, gpu.jacobian) for b in ("warp", "optix"))
    assert torch.equal(warp["qpos"], optix["qpos"]), "physics diverged; parity is meaningless"
    diff = (warp["rgb"].float() - optix["rgb"].float()).abs()
    within = (diff <= 8).float().mean().item()
    print(f"{task}: rgb mean |d| {diff.mean().item():.3f}, within 8 levels {within:.5f}")
    assert diff.mean().item() < 2.0 and within > 0.99
    assert len(warp["scans"]) == len(optix["scans"])
    for a, b in zip(warp["scans"], optix["scans"], strict=True):
        miss_a, miss_b = ~torch.isfinite(a) | (a < 0), ~torch.isfinite(b) | (b < 0)
        assert torch.equal(miss_a, miss_b), "height-scan hit/miss pattern differs"
        hit = ~miss_a
        err = (a[hit] - b[hit]).abs().max().item() if hit.any() else 0.0
        print(f"{task}: {int(hit.sum())} scan hits, max |d| {err:.2e} m")
        assert err <= 1e-3
