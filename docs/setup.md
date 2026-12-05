# setup

```bash
bash scripts/setup/sync_deps.sh              # creates .venv; vibe + all code rows in one resolution
bash scripts/setup/sync_deps.sh --deploy     # + onnxruntime, for export-agent
bash scripts/setup/sync_deps.sh --deploy --optix  # + the optional OptiX renderer
source .venv/bin/activate                   # for train/play/export commands
bash scripts/setup/sync_data.sh [MODE...]    # data rows + staged terrain: all | inhouse | omre | grail
bash scripts/setup/sync_deps.sh --check      # source SHAs, patches, editable origins, locked packages
bash scripts/setup/sync_data.sh --check      # locked data checkout pins, no downloads
```

| mode | fetches | for |
|---|---|---|
| `inhouse` | retargeted motions (only the clips a task uses, `*.npz` only) + the generated nominal stand | Repose, Uolm, Dodge |
| `omre` / `grail` | OmniRetarget / GRAIL terrain, staged by orcs | PerLoco |

Both scripts are idempotent: re-run after a `deps.lock` bump. Code setup creates
Vibe's Python 3.12 `./.venv` if absent. It rejects an unrelated active environment
or an existing environment with the wrong Python version. Installs are editable
only: vibe finds `data/` by walking up to the repo root. Data staging resolves the
task rosters from metadata alone, so it runs on a pointer-only checkout.

Trained on RTX 3090, L40S and RTX 5090 (Linux) at 4096 envs.

## simulator stack

| component | pin |
|---|---|
| Python | 3.12.12 |
| mjlab | main `a982b21` + ORCS's `mjlab_core.patch` + ViBe's `patches/mjlab_rendering.patch` (`1.6.0+orcs.20261202`) |
| MuJoCo Warp | release v4.1.0 (`f102bd8`) + ViBe's `patches/mujoco_warp_optix.patch` |
| MuJoCo / Warp / viewer | `mujoco-core` 4.1.0 · `warp-lang` 1.20.0 · `mjviser` 0.0.17 |
| OptiX (optional) | `warp-optix` 0.3.0, PyOptiX 9.1.1; NVIDIA driver R590+ |
| rsl_rl / mocke / assets / motions | unchanged from v0.1.x |

`deps.lock` owns Git revisions and patch order; `pyproject.toml` the supported
versions; `requirements.lock` the tested registry packages (regenerate it with the
command in [CONTRIBUTING](../CONTRIBUTING.md)). Patches are verified on every sync
and refused if a dependency checkout carries other edits ([patches](../patches/README.md)).

Warp renders by default; OptiX is selected per run (`--env.render-backend optix`,
[tasks](tasks.md#per-run-flags)) and never falls back silently. The two renderers
need not produce pixel-identical frames, so a renderer change is a new training
condition. Physics determinism is opt-in (`--env.sim.deterministic True`) and holds
for one GPU model, world count, software stack and seed set.

## dependencies

```
rsl_rl ──► mocke ──► orcs ──► vibe       one direction; a term lives in exactly one repo
```

| repo | owns |
|---|---|
| [rsl_rl](https://github.com/lok-i/rsl_rl) (fork) | PPO + PPOAux, the SONIC/adapter models, the extractor |
| [mocke](https://github.com/lok-i/mocke) | the frozen SONIC base: checkpoint + its obs/action contract |
| [orcs](https://github.com/lok-i/orcs) | the privileged tasks, shared simulator patch, G1 mechanics, CCD policy, release evaluation |
| vibe | everything downstream of the camera, including renderer patches |

`deps.lock` pins each at a SHA; bump = edit `sha`, re-run the sync. One venv holds one
editable install per package, so vibe's lock wins over orcs's; `orcs.core.deps` prints the
live-vs-validated diff at import. `sync_deps.sh` passes all editables and requested
extras to one uv resolution. Do not install extras independently or run `uv sync`
inside dependencies: that can replace the rsl_rl fork.

The released ViBe 0.1.3 uses ORCS v0.1.1 plus its `mjviser` pin (`d9ac142`). This
line (`0.2.0.dev0`) uses ORCS's `feat/mjlab-upgrade` with ViBe's existing asset and
motion-data pins; advancing the shared motion-data pin would also add demonstrations
to Uolm's training roster.

## failure modes

| symptom | cause | fix |
|---|---|---|
| OptiX import reports `Unsupported ABI version` | OptiX 9.1 requires an R590+ driver | use Warp on this machine, or run OptiX on a compatible host |
| source patch check fails | dependency edits differ from the committed patch | inspect and preserve the edits before resyncing; setup will not overwrite them |
| a model class is missing (`SonicWithAdapterModel`, `CrossAttentionExtractor`, …) | a later `pip install` re-resolved vibe, and mjlab's `rsl-rl-lib` pin replaced the fork | re-run `sync_deps.sh`; add extras through its flags (`--deploy`, `--optix`), never `pip install -e .[...]` |
| `import mujoco` fails (`libmujoco.so…: cannot open shared object file`), or `uv pip list` shows both `mujoco` and `mujoco-core` | both MuJoCo distributions install into the same `mujoco` package; this stack uses `mujoco-core` 4.x with `mjviser` 0.0.17 | `rm -rf .venv`, then the install steps again; a re-sync cannot remove the extra files |
| `Retired ViBe environment variables are set` | a pre-0.2 shell exports `VIBE_RENDER_BACKEND`, `VIBE_NCCDMAX` or `VIBE_AMP` | unset it; the message names its flag ([environment](environment.md)) |
| `--check` DRIFT before a sync | stale checkout | run the sync |
| `--check` DRIFT that survives a sync | the pinned SHA is not on the remote | push the dependency first, then re-sync |
| `fatal: error reading section header 'acknowledgments'` on a manual fetch | a hand-cloned HF worktree offers a `refs/remotes/origin/pr/N` the server cannot reach | `git -C <repo> update-ref -d refs/remotes/origin/pr/<N>` (the scripts already fetch with `negotiationAlgorithm=noop`) |
| git-lfs `pthread_create failed` / `SIGABRT` | a shared login node's process cap | `LFS_JOBS=1 LFS_GOMAXPROCS=2`, or sync from a compute node |
| every `Uolm` task missing | object XMLs not generated on this machine | `assets generate` (the sync runs it) |
| a `Vibe-*` task missing from `list-envs` (train/play: "invalid choice") | its data is not staged; registration skips instead of raising | `sync_data.sh inhouse` (Repose, Uolm, Dodge) / `omre grail` (PerLoco); why: `python -c "import mjlab, vibe; print(vibe.tasks.<family>.config.g1.SKIP_REASON)"` |
| `CCD overflow` on stderr (mesh-object tasks) | the per-world collision scratch cap (ORCS default 64) is too low | `--env.sim.nccdmax N` on train, or `ORCS_NCCDMAX=N` |
| a `Vibe-*` task fails to register when a script imports `orcs` first | mjlab's task scan re-enters orcs mid-import | `import mjlab` before `import orcs` |
