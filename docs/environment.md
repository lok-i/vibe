# environment variables

Variables locate files or set up a viewer. Anything that changes a run is a flag, recorded
in the run's config ([tasks](tasks.md#per-run-flags)).

| variable | default | effect |
|---|---|---|
| `VIBE_ROOT` | walk up to `pyproject.toml` + `deps.lock` | repo root |
| `VIBE_DATA_ROOT` | `<root>/data` | datasets |
| `VIBE_DEPS_ROOT` | `<root>/dependencies` | dependency checkouts |
| `VIBE_RELEASE_ROOT` | `~/.cache/vibe/releases` | released-checkpoint cache |
| `VIBE_REC_DIR` | checkpoint dir, else `videos/<task>/<agent>` | recorder output ([record](record.md)) |
| `VIBE_POSE_DIR` | `videos` | saved camera poses |
| `VIBE_PAUSED` | unset | non-empty: Viser play starts paused |
| `VIBE_REC` | unset | old name of `VIBE_PAUSED` |
| `ORCS_NCCDMAX` | 64 | per-world CCD rows when `--env.sim.nccdmax` is unset (ORCS) |

ViBe passes its roots to ORCS as `ORCS_*`; an `ORCS_*` value already set wins.

## retired

Set to any non-empty value, these stop `train`, `play` and `export-agent` before any GPU
work, naming the replacement. Empty values are ignored.

| variable | replacement |
|---|---|
| `VIBE_RENDER_BACKEND` | `--env.render-backend {warp,optix}` on train, play and export-agent |
| `VIBE_NCCDMAX` | `--env.sim.nccdmax N` on train, or `ORCS_NCCDMAX` |
| `VIBE_AMP` | `--agent.amp-dtype` on train (a deprecated diagnostic) |
