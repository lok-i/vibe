# ORCS upgrade handoff

Transfer ledger for the later ViBe cleanup. Task, policy and training recipes
are unchanged by these moves.

| Previous owner/location | New owner/location | Reason / coverage |
|---|---|---|
| ORCS `patches/mjlab-main.patch`: camera backend, capture guard and scene bounds | ViBe `patches/mjlab_rendering.patch` | Camera policy rendering belongs to ViBe; backend guards and rollout smoke checks |
| ORCS `patches/mujoco-warp-optix.patch` | ViBe `patches/mujoco_warp_optix.patch` | Translated OptiX world cells; included GPU image/segmentation regression |
| ORCS-only patch attribution | ViBe `LICENSES/`, notices, patch README and `.gitattributes` | ViBe now ships modified upstream excerpts; preserve licenses and unified-diff whitespace |
| ORCS setup `--optix` and package extra | Existing ViBe setup `--optix` and extra | ORCS has no camera policy; ViBe owns optional renderer installation |
| ViBe `test_determinism.py`: simulator flag and world-frame rewards | ORCS `tests/test_mjlab_compat.py` | Shared control contracts; CPU tests |
| ViBe `test_rendering.py`: geom/site quaternion pose API | ORCS `tests/test_mjlab_compat.py` | Shared simulator compatibility; CPU test |
| ORCS `patches/mjlab-core.patch` | ORCS `patches/mjlab_core.patch`; ViBe lock reference updated | Filename only; same pinned backend |
| New ViBe renderer patch filenames | `mjlab_rendering.patch`, `mujoco_warp_optix.patch` | Snake_case names; patch contents unchanged |
| Duplicated play flag assignments in ORCS and ViBe | Patched mjlab `EnvironmentOverrides.apply_to` | Omitted CLI flags preserve factory values; explicit overrides win |
| Native viewer's asynchronous close | ORCS core mjlab patch, inherited by ViBe | Own and join the render thread before GLFW exits; actual CLI shutdown checks |

ORCS retains sensor warmup, quaternion compatibility, deterministic physics/CLI
and saved reward imports in `patches/mjlab_core.patch`. ViBe's lock composes that
patch with its renderer overlay; the patch helper now verifies ordered overlays.
The core patch also makes absent mesh-variant slots safe for CPU viewers;
unused slots are transparent so Viser never meshes zero-radius placeholders.
Uolm's reference ghost now syncs complete per-world model fields and retains
one model per displayed world, matching Viser's deferred mesh cache.
These viewer fixes leave GPU geometry and task mechanics unchanged.
The shared simulator config also controls iteration-limit printing through
`warn_solver_iterations` (default false); ViBe's initial-agent play path forwards
the CLI flag. Capacity warnings and solver settings are preserved.
Each top-level setup uses its own requirements constraints and one uv resolution.
The patched mjlab version label is now `1.6.0+orcs.20261128`; its shared
compatibility layer no longer carries a ViBe-specific package label.

ORCS `10e6988cb36aedad092c4289acb4cf32f05066bc` is pushed on
`feat/mjlab-upgrade`: [PR #14](https://github.com/lok-i/orcs/pull/14).
Before publishing ViBe: repin its lock to the reviewed ORCS commit and verify
fresh setup. Before ORCS merge: released-policy playback review and the
planned standalone sanity training. Keep detailed results and checkpoint
snapshots under `logs/`; retain released-checkpoint provenance unchanged.
