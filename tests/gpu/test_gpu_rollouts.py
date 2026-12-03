"""Every task steps, renders and resets on the selected backend; released actors act."""

import gc

import harness
import pytest
import torch

TASKS = (
    "Vibe-Repose-BigCubeFloor-ImgFeat-Ext",
    "Vibe-Repose-SmallCubeTable-ImgFeat-Ext",
    "Vibe-Uolm-ImgFeat-Ext",
    "Vibe-Dodge-ConeFast-ImgFeat-Ext",
    "Vibe-PerLoco-Grail-ImgFeat-Ext",
    "Vibe-PerLoco-OmRe-ImgFeat-Ext",
)
RELEASED = tuple(t for t in TASKS if t != "Vibe-Repose-SmallCubeTable-ImgFeat-Ext")


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("play", [False, True], ids=["train", "play"])
@pytest.mark.parametrize("task", TASKS)
def test_task_steps_renders_and_resets(gpu, task, play):
    env = harness.build_env(task, play=play, num_envs=gpu.num_envs, backend=gpu.backend)
    try:
        context = env.scene.sensor_context
        assert env.sim.step_graph is not None, "physics CUDA graph was lost"
        assert (env.sim.sense_graph is not None) == (gpu.backend == "warp")
        if "-PerLoco-" in task:
            assert context.raycast_sensors, "PerLoco's privileged scanner is missing"
        obs, _ = env.reset()
        zero = torch.zeros((gpu.num_envs, env.action_manager.total_action_dim), device="cuda:0")
        for step in range(32):
            obs, reward, _, _, _ = env.step(zero)
            harness.finite(obs)
            harness.finite(reward)
            if step == 16:
                env.reset(env_ids=torch.tensor([0, gpu.num_envs - 1], device="cuda:0").unique())
        rgb = env.scene["head_cam"].data.rgb
        assert rgb.dtype == torch.uint8 and rgb.shape[0] == gpu.num_envs
        assert int(rgb.max()) > int(rgb.min()), "camera produced a constant frame"
        if "-Uolm-" in task and gpu.num_envs >= 6:
            assert len(set(env.sim.world_to_variant["object"].tolist())) == 6
    finally:
        env.close()


@pytest.mark.parametrize("task", RELEASED)
def test_released_actor_acts_on_play_config(gpu, task):
    env = harness.build_env(task, play=True, num_envs=2, backend=gpu.backend)
    try:
        _, wrapped, policy, _ = harness.build_agent(env, task, "release")
        obs = wrapped.get_observations()
        with torch.inference_mode():
            for _ in range(24):
                action = policy(obs)
                harness.finite(action)
                obs, reward, _, _ = wrapped.step(action)
                harness.finite(reward)
    finally:
        env.close()


def test_one_ppo_update_changes_the_adapter(gpu):
    task = "Vibe-Repose-BigCubeFloor-ImgFeat-Ext"
    env = harness.build_env(task, play=False, num_envs=4, backend=gpu.backend)
    try:
        runner, _, _, _ = harness.build_agent(env, task, "initial", num_steps_per_env=8,
                                              num_learning_epochs=1, num_mini_batches=1)
        model = runner.alg.get_policy()
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        runner.learn(num_learning_iterations=1)
        assert any(not torch.equal(before[n], p) for n, p in model.named_parameters()
                   if n in before), "PPO did not update any trainable parameter"
        harness.finite(dict(model.named_parameters()))
    finally:
        env.close()


def test_visual_dr_options_build_and_render(gpu):
    from vibe.core.rendering import VisualDrCfg

    options = VisualDrCfg(lighting=True, floor_material=True, floor_textures=True)
    env = harness.build_env("Vibe-Repose-BigCubeFloor-ImgFeat-Ext", play=False, num_envs=4,
                            backend=gpu.backend, visual_dr=options)
    try:
        env.reset()
        zero = torch.zeros((4, env.action_manager.total_action_dim), device="cuda:0")
        for _ in range(8):
            env.step(zero)
        rgb = env.scene["head_cam"].data.rgb
        assert int(rgb.max()) > int(rgb.min())
    finally:
        env.close()


def test_repose_critic_has_the_released_534_inputs(gpu):
    env = harness.build_env("Vibe-Repose-BigCubeFloor-ImgFeat-Ext", play=False, num_envs=2,
                            backend=gpu.backend)
    try:
        assert env.observation_manager.group_obs_dim["critic"] == (534,)
    finally:
        env.close()


def test_checkpoint_resumes_actor_critic_and_optimizer(gpu, tmp_path):
    """Train, save, then load everything into a fresh env and runner, as a resume does."""
    task = "Vibe-Repose-BigCubeFloor-ImgFeat-Ext"
    small = dict(num_steps_per_env=8, num_learning_epochs=1, num_mini_batches=1,
                 save_interval=1, logger="tensorboard", upload_model=False)
    for phase in ("train", "resume"):
        env = harness.build_env(task, play=False, num_envs=4, backend=gpu.backend)
        try:
            runner, _, _, _ = harness.build_agent(env, task, "initial",
                                                  log_dir=str(tmp_path / phase), **small)
            if phase == "resume":
                checkpoint = max((tmp_path / "train").glob("model_*.pt"),
                                 key=lambda p: p.stat().st_mtime)
                runner.load(str(checkpoint))  # strict: actor, critic and optimizer
            runner.learn(num_learning_iterations=1)
            harness.finite(dict(runner.alg.get_policy().named_parameters()))
        finally:
            env.close()
            gc.collect()
            torch.cuda.empty_cache()
