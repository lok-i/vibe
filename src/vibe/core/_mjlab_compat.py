"""Every patch vibe applies to mjlab, at `import vibe`. Idempotent; no mjlab fork.

| patch | why | inert when |
|---|---|---|
| `_patch_play_init_agent` | `--agent auto`, `initial`, `release` on play | `--agent zero`, `random`, `trained` |
| `_patch_play_attn_viewer` | viser play gets the attention overlay, camera director and recorder | no head cam / no extractor (panel not built) |
| `_patch_put_data_nccdmax` | caps mujoco_warp's CCD scratch per world (`VIBE_NCCDMAX`, default 64) | the caller passes `nccdmax` itself |
| `_patch_inductor_tf32` | one tf32 API, so Inductor does not crash on the mix | without `--agent.torch-compile-mode` (besides the precision call) |
| `_patch_runner_precision` | apply and record ViBe CUDA accumulation controls before model construction | non-ViBe runner config |
| `_patch_amp_env_override` | `VIBE_AMP=bfloat16` sets the agent amp dtype, play included | `VIBE_AMP` unset |
| `_patch_variant_scene_indexing` | a camera on a variant scene left every entity at body id -1 | the scene spec is not stale |
| `_patch_render_backend_override` | `VIBE_RENDER_BACKEND` selects the policy camera backend for play/export | unset or non-ViBe task |

ORCS owns multi-clip handling, initial-agent execution, mesh warnings and viewer defaults.
ViBe extends the parent's play choices and delegates execution after resolving its checkpoint.
"""

from __future__ import annotations

import importlib
from typing import Literal, get_args, get_type_hints

import orcs.registration  # noqa: F401 -- install parent patches before ViBe wraps them

_APPLIED = False


def apply() -> None:
    """Install ViBe integrations once, after ORCS task discovery."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    _patch_play_init_agent()
    _patch_play_attn_viewer()
    _patch_put_data_nccdmax()
    _patch_inductor_tf32()
    _patch_amp_env_override()
    _patch_variant_scene_indexing()
    _patch_render_backend_override()
    _patch_runner_precision()


def _patch_variant_scene_indexing() -> None:
    """A camera on a VARIANT scene silently aliases every entity to body -1.

    mjSpec assigns element ids at COMPILE and invalidates them on the next
    structural edit. `Scene.__init__` adds sensors AFTER attaching entities, so
    a camera leaves the scene spec dirty (`b.id == -1` for every body). The
    non-variant path recompiles that same spec inside `Simulation`, which
    restores them — but `build_variant_model` compiles a `spec.copy()`, so the
    scene's own spec stays dirty and `Entity._compute_indexing` reads -1 into
    `body_ids`. `data.xpos[:, -1]` is the LAST body, so EVERY entity reports the
    same pose: on `Vibe-Uolm-*` the object's pose became the robot's, in the
    obs, the rewards and the terminations at once, with no error anywhere.

    Fix: compile the scene spec before indexing is computed, and only when it is
    actually stale (one extra MjModel build per env construction, never on the
    healthy path). Measured: object body id -1 -> 2, the same id the camera-free
    scene gets. mjlab's to fix properly (compile the original, not a copy);
    until then this is the fix, and it is inert for every non-variant task.
    """
    import functools

    from mjlab.scene import Scene

    if getattr(Scene.initialize, "_vibe_variant_ids", False):
        return
    _orig = Scene.initialize

    @functools.wraps(_orig)
    def initialize(self, *args, **kwargs):
        stale = any(b.id < 0 for e in self.entities.values()
                    for b in e.spec.bodies[1:])
        if stale:
            self.spec.compile()
        return _orig(self, *args, **kwargs)

    initialize._vibe_variant_ids = True  # type: ignore[attr-defined]
    Scene.initialize = initialize


def _patch_amp_env_override() -> None:
    """``VIBE_AMP=bfloat16`` sets the agent's amp dtype on every entry point.

    ``play`` discards every agent-cfg override (``scripts/play.py``:
    ``del remaining_args, agent_cfg``), so ``--agent.amp-dtype`` reaches ``train`` but
    never ``play`` — which is exactly where you want to watch what reduced precision
    does to a frozen WBC. One env var covers play, train and the bench::

        VIBE_AMP=bfloat16 play <task> --viewer native --agent initial

    Rebound on the importing modules too: the scripts do ``from ... import
    load_rl_cfg``, so patching only the registry would miss them.
    """
    import os

    dtype = os.environ.get("VIBE_AMP") or None
    if dtype is None:
        return

    import functools

    import mjlab.tasks.registry as _registry

    _orig = _registry.load_rl_cfg

    @functools.wraps(_orig)
    def load_rl_cfg(*args, **kwargs):
        cfg = _orig(*args, **kwargs)
        if not hasattr(cfg, "amp_dtype"):
            raise TypeError(
                f"VIBE_AMP={dtype} but {type(cfg).__name__} has no `amp_dtype` field "
                "(only VibeRunnerCfg declares it)."
            )
        cfg.amp_dtype = dtype
        print(f"[vibe] VIBE_AMP: agent amp_dtype = {dtype}")
        return cfg

    _registry.load_rl_cfg = load_rl_cfg
    for name in ("mjlab.scripts.play", "mjlab.scripts.train"):
        try:
            importlib.import_module(name).load_rl_cfg = load_rl_cfg  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            print(f"[vibe] VIBE_AMP not applied to {name}: {exc}")


def _patch_inductor_tf32() -> None:
    """Keep the two torch tf32 APIs consistent — Inductor crashes on the mix.

    mjlab's `configure_torch_backends` sets only the NEW api
    (`torch.backends.cuda.matmul.fp32_precision`), while Inductor passes still read
    the LEGACY `allow_tf32` getter; torch 2.12 tracks which was used and raises
    "checking the matmul precision without a specific backend name" during codegen
    of the first compiled forward. Two halves, because disabling `shape_padding`
    alone was not enough: also swap in the UNIFIED
    `torch.set_float32_matmul_precision`, which sets both.

    The unified precision call is live behavior on every run; the rest is inert
    without `--agent.torch-compile-mode`. Note it does NOT clear the autotune-path
    crash — only `mode="default"` does.
    """
    import torch

    try:
        import torch._inductor.config as ic

        ic.shape_padding = False
    except Exception as exc:  # noqa: BLE001
        print(f"[vibe] inductor shape_padding not disabled: {exc}")

    def _configure(allow_tf32: bool = True, deterministic: bool = False) -> None:
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic

    import mjlab.utils.torch as _mut

    _mut.configure_torch_backends = _configure
    for name in ("mjlab.scripts.train", "mjlab.scripts.play"):
        try:
            mod = importlib.import_module(name)
            if hasattr(mod, "configure_torch_backends"):
                mod.configure_torch_backends = _configure
        except Exception as exc:  # noqa: BLE001
            print(f"[vibe] tf32 patch skipped for {name}: {exc}")


def _patch_play_attn_viewer() -> None:
    """Swap play's ``ViserPlayViewer`` for the cross-attention overlay subclass.

    Inert everywhere it doesn't apply: the panel builds only when a head_cam
    sensor AND a live ``CrossAttentionExtractor`` tap both exist (see
    ``vibe.viz.AttnViserPlayViewer.setup``). A failed viz import (viser /
    matplotlib) never breaks play — we simply keep the stock viewer.
    """
    play = importlib.import_module("mjlab.scripts.play")
    if getattr(play, "_vibe_attn_viewer", False):
        return
    try:
        from vibe.viz import AttnViserPlayViewer
    except Exception as exc:  # noqa: BLE001
        print(f"[vibe] attention overlay unavailable ({exc}); using stock viewer.")
        return
    play._vibe_attn_viewer = True
    play.ViserPlayViewer = AttnViserPlayViewer


def _patch_put_data_nccdmax() -> None:
    """Bound mujoco_warp's CCD workspace — the VRAM whale for mesh scenes.

    mjwarp sizes its GJK/EPA + multiccd scratch arrays by ``naccdmax`` rows
    (~6.8 KB/row at ccd_iterations=50), and ``naccdmax`` silently defaults to
    ``nconmax * nworld`` because mjlab's ``Simulation._finish_init`` never
    passes ``nccdmax``. Only mesh-pair candidate contacts consume CCD rows,
    so for the omni-object scenes (nconmax=150+, 12k worlds) the default
    allocates tens of GB of workspace that box/capsule contacts never touch.

    Wrap ``put_data`` to cap CCD rows per world at ``VIBE_NCCDMAX`` (default
    64, clamped to nconmax). Undershoot is loud, not silent: mjwarp printf's
    "CCD overflow - please increase naccdmax" to stderr and drops the
    contact — watch run logs and raise the env var if it appears.
    """
    import functools
    import os

    import mujoco_warp as mjwarp

    if getattr(mjwarp.put_data, "_vibe_nccdmax", False):
        return
    _orig = mjwarp.put_data

    @functools.wraps(_orig)
    def put_data(*args, **kwargs):
        nconmax = kwargs.get("nconmax")
        if (nconmax is not None
                and kwargs.get("nccdmax") is None
                and kwargs.get("naccdmax") is None):
            nccdmax = int(os.environ.get("VIBE_NCCDMAX", "64"))
            kwargs["nccdmax"] = min(nccdmax, nconmax)
        return _orig(*args, **kwargs)

    put_data._vibe_nccdmax = True  # type: ignore[attr-defined]
    mjwarp.put_data = put_data


def _patch_play_init_agent() -> None:
    """Resolve ViBe's auto/release agents, then use ORCS's play implementation.

    Extend the parent's choices so ORCS and upstream agents remain available.
    Releases route by manifest; tasks outside ViBe keep the parent's handler.
    """
    import dataclasses
    from dataclasses import field, make_dataclass

    play = importlib.import_module("mjlab.scripts.play")
    if getattr(play, "_vibe_init_agent", False):
        return
    play._vibe_init_agent = True
    _orig_run_play = play.run_play
    _OrigPlayConfig = play.PlayConfig

    # The three ways a checkpoint can be named. "auto" reads these, so a source
    # added upstream must be added here or it resolves to `initial` and silently
    # rolls out an untrained policy.
    _CKPT_SOURCES = ("wandb_run_path", "registry_name", "checkpoint_file")

    # Default `auto`, against mjlab's "trained": bare `play <task>` looks at the
    # scene with the real model stack (initial), while a named checkpoint with no
    # `--agent` plays those weights (trained). The resolution is always printed.
    # Choices = the parent's UNION vibe's, as a real Literal (make_dataclass:
    # a class-body annotation is a string here, and cannot name a local).
    _agents = get_args(get_type_hints(_OrigPlayConfig)["agent"])
    _agents = tuple(dict.fromkeys(("auto", *_agents, "initial", "release")))
    PlayConfig = make_dataclass(
        "PlayConfig", [("agent", Literal[_agents], field(default="auto"))],
        bases=(_OrigPlayConfig,), frozen=True)

    def run_play(task_id: str, cfg):
        from vibe import release

        requested = cfg.agent
        named = [s for s in _CKPT_SOURCES if getattr(cfg, s, None)]
        flags = ", ".join("--" + s.replace("_", "-") for s in named)
        if cfg.agent == "initial" and named:
            raise ValueError(f"--agent initial loads no checkpoint; drop {flags}")
        if cfg.agent == "release" and task_id in release.released_model_ids():
            if named:
                raise ValueError(f"--agent release cannot be combined with {flags}")
            ckpt = release.ensure_released_model(task_id)
            cfg = dataclasses.replace(cfg, agent="trained", checkpoint_file=str(ckpt))
        elif cfg.agent == "auto":
            resolved = "trained" if named else "initial"
            print(f"[INFO]: agent=auto -> {resolved}"
                  + (f" ({', '.join(named)} given)" if named
                     else " (no checkpoint named)"))
            cfg = dataclasses.replace(cfg, agent=resolved)
        # Stash for the take recorder (`vibe.viz.session`): play never exposes the
        # resolved checkpoint, and a clip is filed under the agent that was ASKED for.
        play._vibe_play_ctx = (task_id, cfg, "release" if requested == "release" else cfg.agent)
        return _orig_run_play(task_id, cfg)

    play.PlayConfig = PlayConfig
    play.run_play = run_play


def _patch_render_backend_override() -> None:
    """Apply the play/export renderer override at construction, after discovery.

    Reading it at registration would reject PerLoco while importing unrelated
    tasks. Keep the chosen backend in the config saved with the run.
    """
    import functools
    import os

    from mjlab.envs import ManagerBasedRlEnv

    from vibe.core.env_cfgs import VibeEnvCfg
    from vibe.core.rendering import configure_backend

    if getattr(ManagerBasedRlEnv.__init__, "_vibe_render_backend", False):
        return
    original = ManagerBasedRlEnv.__init__

    @functools.wraps(original)
    def initialize(self, cfg, *args, **kwargs):
        if isinstance(cfg, VibeEnvCfg):
            backend = os.environ.get("VIBE_RENDER_BACKEND", cfg.render_backend)
            configure_backend(cfg, backend)
            cfg.render_backend = backend
        return original(self, cfg, *args, **kwargs)

    initialize._vibe_render_backend = True
    ManagerBasedRlEnv.__init__ = initialize


def _patch_runner_precision() -> None:
    """Apply ViBe precision controls to both default and task-specific runners."""
    from functools import wraps

    import torch
    from mjlab.rl.runner import MjlabOnPolicyRunner

    from vibe.core.runner import configure_precision

    original = MjlabOnPolicyRunner.__init__

    @wraps(original)
    def init(self, env, train_cfg, log_dir=None, device="cpu"):
        # This field exists only on ViBe configs. Leave other projects untouched.
        precision = None
        if "bf16_reduced_precision_reduction" in train_cfg:
            precision = configure_precision(train_cfg, log_dir)
        original(self, env, train_cfg, log_dir, device)
        if precision is not None and (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            != precision["bf16_reduced_precision_reduction"]
        ):
            raise RuntimeError("BF16 accumulation setting changed during runner initialization")

    MjlabOnPolicyRunner.__init__ = init
