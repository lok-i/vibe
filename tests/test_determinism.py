"""Configuration, comparison and overflow contracts; rollout checks are separate."""

from types import SimpleNamespace

import mujoco_warp as mjwarp
import pytest
import torch
import tyro
from gpu.harness import BufferMonitor, digest, first_difference, qualify


@pytest.mark.parametrize("factory", [False, True])
@pytest.mark.parametrize("override", [None, False, True])
def test_initial_play_preserves_factory_or_explicit_sim_flags(monkeypatch, factory, override):
    import mjlab
    import mjlab.scripts.play as play
    from mjlab.sim import SimulationCfg

    env = SimpleNamespace(sim=SimulationCfg(deterministic=factory,
                                          warn_solver_iterations=factory), seed=42)
    args = ["--agent", "initial", "--device", "cpu"]
    if override is not None:
        args += ["--env.sim.deterministic", str(override),
                 "--env.sim.warn-solver-iterations", str(override)]
    cfg = tyro.cli(play.PlayConfig, args=args, config=mjlab.TYRO_FLAGS)

    class BeforeEnvironment(Exception):
        pass

    def stop(_):
        raise BeforeEnvironment

    monkeypatch.setattr(play, "configure_torch_backends", lambda: None)
    monkeypatch.setattr(play, "load_env_cfg", lambda *a, **k: env)
    monkeypatch.setattr(play, "load_rl_cfg", stop)
    with pytest.raises(BeforeEnvironment):
        play.run_play("Vibe-Repose-BigCubeFloor-ImgFeat-Ext", cfg)
    expected = factory if override is None else override
    assert env.sim.deterministic is expected
    assert env.sim.warn_solver_iterations is expected
    assert env.seed == 42


def test_bit_comparison_detects_perturbation_and_signed_zero():
    x = torch.tensor([0.0, 1.0])
    a = {"obs": digest(x), "step": 0}
    assert first_difference([a], [dict(a)]) is None
    x[1] = torch.nextafter(x[1], torch.tensor(float("inf")))
    difference = first_difference([a], [{**a, "obs": digest(x)}])
    assert difference["record"] == 0 and difference["field"] == "obs"
    assert digest(torch.tensor([0.0])) != digest(torch.tensor([-0.0]))
    assert digest(torch.ones(2, dtype=torch.bfloat16))
    assert first_difference([a], []) == {"record": 0, "field": "record_count"}


def test_buffer_monitor_checks_aggregate_contacts_and_each_world():
    sim = SimpleNamespace(
        data=SimpleNamespace(nacon=torch.tensor([10]), nefc=torch.tensor([3, 8]),
                             overflow=torch.zeros(2, dtype=torch.int32)),
        wp_data=SimpleNamespace(naconmax=20, njmax=16, naccdmax=12),
        wp_model=SimpleNamespace(is_sparse=False), cfg=SimpleNamespace(nconmax=10),
    )
    monitor = BufferMonitor(sim)
    monitor.sample()
    assert monitor.report()["contact_headroom"] == 2
    assert monitor.report()["constraint_headroom"] == 2
    sim.data.overflow[1] = int(mjwarp.OverflowType.LS_ITERATIONS)
    monitor.sample()
    assert monitor.report()["solver_limit_samples"] == 1
    sim.data.overflow[1] = 1
    with pytest.raises(RuntimeError, match="overflow"):
        monitor.sample()


def test_equal_repeats_with_too_little_headroom_do_not_qualify():
    equal = {"equal": True, "first_difference": None}
    roomy = {"buffers": {"headroom_pass": True, "contact_headroom": 2.0,
                         "constraint_headroom": 1.6}}
    tight = {"buffers": {"headroom_pass": False, "contact_headroom": 1.2,
                         "constraint_headroom": 1.6}}
    assert qualify(equal, [roomy, roomy]) == []
    problems = qualify(equal, [roomy, tight])
    assert len(problems) == 1 and "worker 1" in problems[0] and "1.5x" in problems[0]
    assert qualify({"equal": False, "first_difference": {"record": 3}}, [roomy, roomy])
