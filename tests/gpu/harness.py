"""GPU qualification helper: bit digests, capacity checks, env/agent builds, paired workers.

Run as a script it is ONE fresh worker process:
`python tests/gpu/harness.py '<json spec>' <output dir>` (see `worker`).
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import struct
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, replace
from itertools import zip_longest
from pathlib import Path

HEADROOM = 1.5
"""Minimum allocated capacity over the observed peak for a qualified repeat."""


def digest(value) -> str:
    """Hash dtype, shape and raw bits, including signed zero and bfloat16."""
    import torch

    h = hashlib.sha256()

    def update(v):
        if isinstance(v, torch.Tensor):
            t = v.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
            h.update(str((str(v.dtype), tuple(v.shape))).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(v, Mapping) or hasattr(v, "items"):
            for key, child in sorted(v.items(), key=lambda pair: str(pair[0])):
                update(str(key))
                update(child)
        elif isinstance(v, (tuple, list)):
            h.update(str((type(v).__name__, len(v))).encode())
            for child in v:
                update(child)
        elif isinstance(v, float):
            h.update(b"float" + struct.pack("!d", v))
        else:
            h.update(json.dumps(v, sort_keys=True).encode() + b"\0")

    update(value)
    return h.hexdigest()


def first_difference(left, right):
    """Compare ordered records; report the earliest step/iteration and field."""
    for index, (a, b) in enumerate(zip_longest(left, right)):
        if a is None or b is None:
            return {"record": index, "field": "record_count"}
        for key in sorted(a.keys() | b.keys()):
            if a.get(key) != b.get(key):
                return {"record": index, "field": key, "left": a.get(key), "right": b.get(key)}
    return None


class BufferMonitor:
    """Sample every physics substep; never attached to timing runs."""

    def __init__(self, sim):
        self.sim = sim
        self.max_nacon = self.max_nefc = self.samples = 0
        self.solver_limit_samples = 0

    def sample(self):
        from mujoco_warp import OverflowType

        data = self.sim.data
        nacon = int(data.nacon.max())
        nefc = int(data.nefc.max())
        self.max_nacon = max(self.max_nacon, nacon)
        self.max_nefc = max(self.max_nefc, nefc)
        self.samples += 1
        # Iteration limits share this bitfield, but are convergence diagnostics,
        # not buffer exhaustion. Preserve their warnings and report occurrences.
        limits = int(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)
        self.solver_limit_samples += int(bool((data.overflow[:] & limits).any()))
        if (bool((data.overflow[:] & ~limits).any()) or nacon > self.sim.wp_data.naconmax
                or nefc > self.sim.wp_data.njmax):
            raise RuntimeError("MuJoCo Warp buffer overflow: repeatability is invalid")

    def report(self):
        d = self.sim.wp_data
        contact = d.naconmax / self.max_nacon if self.max_nacon else None
        constraint = d.njmax / self.max_nefc if self.max_nefc else None
        return {
            "nconmax_requested": self.sim.cfg.nconmax,
            "naconmax_total": d.naconmax, "njmax_per_world": d.njmax,
            "naccdmax_total": d.naccdmax,
            "max_nacon_total": self.max_nacon, "max_nefc_per_world": self.max_nefc,
            "contact_headroom": contact, "constraint_headroom": constraint,
            "headroom_pass": all(m is None or m >= HEADROOM for m in (contact, constraint)),
            "is_sparse": self.sim.wp_model.is_sparse, "physics_samples": self.samples,
            "solver_limit_samples": self.solver_limit_samples,
        }


def qualify(comparison: dict, summaries: list[dict]) -> list[str]:
    """Why a repeat does NOT qualify; empty means qualified. Equal hashes are not enough."""
    problems = []
    if not comparison["equal"]:
        problems.append(f"repeats differ: {comparison['first_difference']}")
    for i, summary in enumerate(summaries):
        buffers = summary.get("buffers")
        if buffers and not buffers["headroom_pass"]:
            problems.append(
                f"worker {i}: capacity headroom below {HEADROOM}x "
                f"(contact {buffers['contact_headroom']}, "
                f"constraint {buffers['constraint_headroom']})")
    return problems


def finite(value) -> None:
    import torch

    if isinstance(value, torch.Tensor):
        assert torch.isfinite(value).all(), "Non-finite observation, reward or action"
    elif hasattr(value, "values"):
        for child in value.values():
            finite(child)


_CAPTURE = None  # mjlab's own graph-capture predicate, kept once


def build_env(task: str, *, play: bool, num_envs: int, backend: str = "warp",
              deterministic: bool = False, seed: int = 42, visual_dr=None,
              jacobian: str = "auto", graphs: str = "on"):
    """Construct a task through its registered config plus explicit run options only.

    `graphs="off"` is test-only: mjlab has no public switch for CUDA graph capture."""
    import mjlab  # noqa: F401 -- task discovery before ORCS/ViBe imports
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sim.sim import Simulation
    from mjlab.tasks.registry import load_env_cfg

    global _CAPTURE
    _CAPTURE = _CAPTURE or Simulation._can_capture_graphs
    Simulation._can_capture_graphs = _CAPTURE if graphs == "on" else (lambda self: False)

    from vibe.core.rendering import VisualDrCfg

    cfg = load_env_cfg(task, play=play)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.sim.deterministic = deterministic
    cfg.sim.mujoco.jacobian = jacobian
    cfg = replace(cfg, render_backend=backend, visual_dr=visual_dr or VisualDrCfg())
    ManagerBasedRlEnv.seed(seed)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    if env.scene.sensor_context.render_context.backend != backend:
        raise RuntimeError(f"Requested renderer {backend!r} silently fell back")
    return env


def build_agent(env, task: str, agent: str, *, log_dir=None, **overrides):
    """(runner, wrapped env, inference policy) for agent = initial | release."""
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    from vibe.release import ensure_released_model

    agent_cfg = load_rl_cfg(task)
    for name, value in overrides.items():
        target = agent_cfg.algorithm if name in ("num_learning_epochs", "num_mini_batches") else agent_cfg
        setattr(target, name, value)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(
        wrapped, asdict(agent_cfg), log_dir=log_dir, device="cuda:0")
    if agent == "release":
        counter = env.common_step_counter
        runner.load(str(ensure_released_model(task)), load_cfg={"actor": True},
                    strict=True, map_location="cuda:0")
        # Actor-only evaluation must not advance the curriculum to the saved counter.
        env.common_step_counter = counter
    return runner, wrapped, runner.get_inference_policy(device="cuda:0"), agent_cfg


def worker(spec: dict, out: Path) -> None:
    """One fresh process: rollout (hashed, capacity-monitored), ppo (hashed) or benchmark."""
    import threading

    import torch
    import warp as wp

    out.mkdir(parents=True, exist_ok=False)
    env = build_env(spec["task"], play=False, num_envs=spec["num_envs"],
                    backend=spec["backend"], deterministic=spec["deterministic"],
                    seed=spec["seed"], jacobian=spec["jacobian"], graphs=spec["graphs"])
    memory, stop = [], threading.Event()

    def sample_memory():  # device-wide, so Warp allocations count too
        while not stop.is_set():
            free, total = torch.cuda.mem_get_info()
            memory.append(total - free)
            stop.wait(0.1)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    try:
        assert bool(env.sim.wp_model.opt.deterministic) == spec["deterministic"]
        assert env.sim.use_cuda_graph == (spec["graphs"] == "on")
        mode = spec["mode"]
        overrides = {"seed": spec["seed"], "logger": "tensorboard", "upload_model": False}
        runner, wrapped, policy, agent_cfg = build_agent(
            env, spec["task"], "release" if mode == "rollout" else "initial",
            log_dir=None if mode == "rollout" else str(out), **overrides)
        summary = {**spec, "gpu": torch.cuda.get_device_name(),
                   "is_sparse": env.sim.wp_model.is_sparse}
        with (out / "records.jsonl").open("w") as records:
            def record(row):
                records.write(json.dumps(row, sort_keys=True) + "\n")

            if mode == "rollout":
                monitor = BufferMonitor(env.sim)
                env.sim.add_data_listener(monitor.sample)
                obs, _ = env.reset()
                resets = 0
                with torch.inference_mode():
                    for step in range(spec["steps"]):
                        action = policy(wrapped._to_tensordict(obs))
                        if agent_cfg.clip_actions is not None:
                            action = action.clamp(-agent_cfg.clip_actions, agent_cfg.clip_actions)
                        obs, reward, terminated, truncated, _ = env.step(action)
                        tensors = {"action": action, "reward": reward,
                                   "terminated": terminated, "truncated": truncated,
                                   **{n: getattr(env.sim.data, n)[:] for n in
                                      ("qpos", "qvel", "qacc_warmstart", "sensordata")},
                                   **{f"obs/{n}": v for n, v in obs.items()}}
                        record({"step": step, **{k: digest(v) for k, v in tensors.items()}})
                        resets += int((terminated | truncated).sum())
                        if step == spec["steps"] // 2:
                            obs, _ = env.reset(env_ids=torch.tensor([0], device=env.device))
                summary.update(buffers=monitor.report(), automatic_resets=resets,
                               explicit_partial_resets=1)
            else:
                rows, timings = {}, []
                original_init, original_log = runner.logger.init_logging_writer, runner.logger.log

                def init_writer():
                    original_init()
                    add = runner.logger.writer.add_scalar

                    def add_scalar(tag, value, *a, **kw):
                        if not tag.startswith("Perf/") and not tag.endswith("/time"):
                            rows[tag] = digest(float(value))
                        return add(tag, value, *a, **kw)

                    runner.logger.writer.add_scalar = add_scalar

                def log(**kw):
                    original_log(**kw)
                    timings.append({"collection": kw["collect_time"], "learning": kw["learn_time"]})
                    if mode == "ppo":
                        record({"iteration": kw["it"], **{f"scalar/{k}": v for k, v in rows.items()},
                                **{f"state/{k}": digest(v) for k, v in runner.alg.save().items()},
                                "rng/torch": digest(torch.get_rng_state()),
                                "rng/cuda": digest(torch.cuda.get_rng_state())})
                    rows.clear()

                runner.logger.init_logging_writer = init_writer
                runner.logger.log = log
                runner.learn(num_learning_iterations=spec["iterations"])
                warmed = timings[min(5, len(timings) - 1):]
                summary.update(mean_collection_s=statistics.mean(t["collection"] for t in warmed),
                               mean_learning_s=statistics.mean(t["learning"] for t in warmed))
                if mode == "benchmark":  # separate physics microbenchmark, same scene
                    for _ in range(20):
                        env.sim.step()
                    wp.synchronize()
                    start = time.perf_counter()
                    for _ in range(200):
                        env.sim.step()
                    wp.synchronize()
                    summary["physics_step_s"] = (time.perf_counter() - start) / 200
        summary.update(sampled_peak_device_bytes=max(memory),
                       torch_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        stop.set()
        sampler.join(timeout=2)
        env.close()


def run_workers(spec: dict, root: Path, count: int = 2) -> tuple[list[dict], dict | None]:
    """Run `count` fresh worker processes; compare their records when there are two."""
    for i in range(count):
        out = root / f"worker-{i}"
        log = root / f"worker-{i}.log"
        with log.open("w") as stream:
            result = subprocess.run(
                [sys.executable, "-u", __file__, json.dumps(spec), str(out)],
                stdout=stream, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONHASHSEED": str(spec["seed"])})
        if result.returncode:
            tail = "".join(log.read_text().splitlines(keepends=True)[-25:])
            raise RuntimeError(f"worker {i} failed (exit {result.returncode}):\n{tail}")
    summaries = [json.loads((root / f"worker-{i}/summary.json").read_text()) for i in range(count)]
    if count < 2:
        return summaries, None
    with (root / "worker-0/records.jsonl").open() as a, (root / "worker-1/records.jsonl").open() as b:
        difference = first_difference((json.loads(s) for s in a), (json.loads(s) for s in b))
    return summaries, {"equal": difference is None, "first_difference": difference}


if __name__ == "__main__":
    import mjlab  # noqa: F401 -- task discovery before ORCS/ViBe imports

    worker(json.loads(sys.argv[1]), Path(sys.argv[2]))
