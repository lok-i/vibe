# Contributing

- Setup and commands: [README](readme.md) and [setup guide](docs/setup.md).
- Task contracts and design: [tasks](docs/tasks.md) and [architecture](docs/architecture.md).
- PR structure: [template](.github/PULL_REQUEST_TEMPLATE.md).

## Write for review

- **Points over paragraphs. Tables for comparisons. Links for detail.**
- Lead with the problem and resulting behavior. Describe the final change.
- One verb-first line per bullet (Fixes, Adds, Removes); concrete names, direct links.
- State the release impact; under Breaking Changes write **None** or the migration.
- Keep small PRs small: delete empty template sections and rows.
- Results: one recipe for both columns; name the `Z*` key ([metrics](docs/metrics.md)),
  seeds and W&B runs; rank runs by reward against wall-clock, not FPS.
- Report commands and observed results, including skipped checks and their limits.
- Link larger evidence; keep development history and raw debug logs out of the description.

## Changes and dependencies

| Change | Include |
|---|---|
| Task or runtime behavior | Before/after behavior, reproduction command and relevant rollout evidence |
| Git dependency | Upstream PR, old → new SHA in `deps.lock`, setup and compatibility checks |
| Motion data or assets | Effect on selected clips, physics and policy observations |
| Released checkpoint | Immutable revision and checksum in `src/vibe/release.json` |
| Third-party code or data | Attribution, license and access conditions in [notices](THIRD_PARTY_NOTICES.md) |

- ViBe owns its dependency lock. A code upgrade does not require adopting every upstream data pin.
- Change shared mechanics in their owning repository; use published upstream commits when repinning.
- Preserve released checkpoint provenance; record newly validated compatibility separately.
- Keep datasets, checkpoints, recordings and investigation logs out of source commits.

## Validate the change

| Scope | Check |
|---|---|
| Every PR | `git diff --check`; review the final diff |
| Python | `.venv/bin/ruff check src tests`; `.venv/bin/python -m pytest tests/` (CPU contracts) |
| Packaging or shared dependencies | Full contract suite; inspect task registration and missing-data skips |
| Simulator, rendering or task runtime | `.venv/bin/python -m pytest tests/gpu` (add `--render-backend optix` on an R590+ host) |
| Released-policy behavior | `vibe-evaluate-release` (all released actors vs the packaged reference) |
| Determinism at production size | `pytest tests/gpu/test_gpu_repeat.py --repeat-envs 4096 --repeat-steps 1000` on the target GPU |
| Dependency pins | `bash scripts/setup/sync_deps.sh --check`; `bash scripts/setup/sync_data.sh --check` |
| Documentation only | Verify links, commands and examples |

Add tests for meaningful contracts. Config tests do not establish rollout parity;
state what was not checked and why. Keep detailed local evidence under `logs/`.

Regenerate `requirements.lock` after syncing `deps.lock` (remove `-c` to upgrade):

```bash
uv pip compile --no-sources --python .venv/bin/python -c requirements.lock \
  --no-emit-package vibe --no-emit-package orcs --no-emit-package drcl-sim-assets \
  --no-emit-package mocke --no-emit-package rsl-rl-lib --no-emit-package mjlab \
  --no-emit-package mujoco-warp --no-annotate --no-header -o requirements.lock - <<'EOF'
-e .[dev,perloco,deploy,optix]
-e dependencies/assets
-e dependencies/mocke
-e dependencies/rsl_rl
-e dependencies/orcs
-e dependencies/mjlab
-e dependencies/mujoco_warp
EOF
```

Git revisions stay in `deps.lock`; keep the file's header comment.
