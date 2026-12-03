# tasks

```
Vibe-<Task>[-<Source|Scene>]-<Extero>[-<Suffix>]
```

Every task adapts the frozen SONIC base, so the base is not a token. A slot with only one
value is dropped. `list-envs` prints the registered ids, including the `Orcs-*` / `Mocke-*`
ids the dependencies register.

| slot | token | meaning |
|---|---|---|
| Task | `Repose` | reorient a 6-colour cube until the commanded colour faces up |
| | `PerLoco` | perceptive locomotion over staged terrain |
| | `Uolm` | uni-object loco-manipulation over a six-object roster |
| | `Dodge` | evade a thrown ball; the reference is a still stand, so all evasion comes from the adapter |
| Source (PerLoco) | `Grail` · `OmRe` | GRAIL curbs · OmniRetarget climbs |
| Scene (Repose) | `BigCubeFloor` · `SmallCubeTable` | 0.61 m cube on the floor · 0.36 m cube onto a per-clip table |
| Scene (Dodge) | `ConeFast` | indoor room, faster throws from farther out, 64-px camera |
| Extero | `ObjKin` | privileged object state: the twin row (Repose only; orcs registers the others) |
| | `ImgFeat` | frozen-encoder features from the head camera |
| | `ImgRgb` | raw RGB into a trainable CNN: the vision-stack baseline |
| Suffix | *(none)* | features go straight into the adapter, no extractor |
| | `Ext` | cross-attention extractor → z, trained by PPO alone |
| | `Sfd` | + supervised forward-dynamics aux loss |
| | `Lfd` | + latent forward-dynamics aux loss, against an EMA target |

## twins

| vibe (vision) | privileged twin | swapped for the camera |
|---|---|---|
| `Vibe-Repose-BigCubeFloor-ImgFeat{,-Ext,-Sfd,-Lfd}` | `Vibe-Repose-BigCubeFloor-ObjKin` | object kinematics |
| `Vibe-Repose-SmallCubeTable-ImgFeat-Ext` | — | (new scene: small cube onto a table) |
| `Vibe-PerLoco-{Grail,OmRe}-ImgFeat-Ext` | `Orcs-PerLoco-{Grail,OmRe}-AdaptSonic` | height scan |
| `Vibe-Uolm-ImgFeat-Ext` | `Orcs-Uolm-AdaptSonic` | object kinematics + id |
| `Vibe-Dodge-{,ConeFast-}ImgFeat-Ext` | `Orcs-Dodge-AdaptSonic` | ball kinematics |
| `Vibe-Repose-BigCubeFloor-ImgRgb` | `…-ImgFeat-Ext` | frozen encoder → trainable CNN |

The critic stays privileged in every row.

## per-run flags

A knob varied between runs of one task is a flag, not a token. Both are recorded in the run cfg.

| flag | varies | default |
|---|---|---|
| `--env.img-encoder <hf-id>` | the frozen backbone, rebinding both image terms at once ([encoders](#encoders)) | Theia-tiny |
| `--env.render-backend optix` | camera renderer on train, play and export-agent; PerLoco's scanner traces with it too (driver R590+) | `warp` |
| `--env.sim.deterministic True` | bit-repeatable physics for one GPU model, world count, software stack and seed set | off |
| `--env.sim.nccdmax N` | per-world CCD rows for mesh contacts (train) | ORCS: `ORCS_NCCDMAX`, 64 |
| `--env.visual-dr.lighting True` | native startup diffuse/ambient variation (train only) | off |
| `--env.visual-dr.floor-material True` / `--env.visual-dr.floor-textures True` | native startup plane-floor variation (Repose/Uolm; excludes rooms and generated terrain) | off |
| `--agent.amp-dtype bfloat16` | actor/critic autocast — a deprecated diagnostic; gate on `Diagnostics/logp_drift_mb0` ([metrics](metrics.md)) | off |
| `--agent.drop-query-rows q_proprio` | which extractor attention rows exist (z stays 128-d) | none dropped |
| `--num-envs 27` (play, `OmRe`) | fills all 9 terrain tiles | |

## train

The released runs' flags. The anneal ends before the run does: shorten both together.

```bash
train Vibe-Repose-BigCubeFloor-ImgFeat-Ext --env.scene.num-envs 4096 \
  --agent.max-iterations 60000 --env.commands.motion.init-phase-anneal-iterations 50000
train Vibe-Uolm-ImgFeat-Ext --env.scene.num-envs 4096 \
  --agent.max-iterations 25000 --env.commands.motion.init-phase-anneal-iterations 20000
train Vibe-PerLoco-Grail-ImgFeat-Ext --env.scene.num-envs 4096 \
  --agent.max-iterations 15000 --env.commands.motion.init-phase-anneal-iterations 10000
train Vibe-PerLoco-OmRe-ImgFeat-Ext --env.scene.num-envs 4096 \
  --agent.max-iterations 15000 --env.commands.motion.init-phase-anneal-iterations 10000
train Vibe-Dodge-ConeFast-ImgFeat-Ext --env.scene.num-envs 4096 \
  --agent.max-iterations 15000
```

Repose's critic is the released 534-input layout: it omits `robot_root_pos_env` and
`object_id`, which the shared critic gained after the release. Checkpoints from
v0.1.2–0.1.3 (538 inputs) load actor-only; a full resume fails on the critic shape.

To compare against the released Repose run (`vbp/repose/011pgzbh`), keep its recipe:

```bash
train Vibe-Repose-BigCubeFloor-ImgFeat-Ext --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.num-steps-per-env 24 --agent.max-iterations 60000 --agent.save-interval 2000 \
  --env.commands.motion.init-phase-anneal-iterations 50000 [--env.render-backend optix]
```

Use `--agent.max-iterations 2 --agent.logger tensorboard` for a bounded preflight. A
capped comparison keeps the 50,000-iteration anneal so the early curriculum matches.
Physics, renderer and camera DR changes can still change trajectories.

`vibe-evaluate-release [TASK] [--render-backend optix]` checks every released actor's
complete-episode returns (play configuration, 256 worlds × 3 seeds) against the packaged
reference `src/vibe/release_returns.json`, recorded on v0.1.3 with Warp. The band is
`max(3σ, 2%, 0.1)`; the renderer used is recorded in the report.

## encoders

```bash
train <ImgFeat-task> --env.img-encoder facebook/dinov3-vits16plus-pretrain-lvd1689m
```

| `--env.img-encoder` | C | note |
|---|---|---|
| `theia-tiny-patch16-224-cddsv` | 192 | default, released checkpoints |
| `facebook/dinov3-vits16plus-pretrain-lvd1689m` | 384 | HF-gated |
| `facebook/dinov2-small` | 384 | |
| `google/siglip2-base-patch16-224` | 768 | |
| `wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M` | 512 | |
| `openai/clip-vit-base-patch32` | 768 | fewer tokens (patch 32) |

`play` · `export-agent`: Theia-tiny only. `export-encoder --tag <tag>`: all six ([export](export.md)).

Each task's rationale (LoRA rank, query rows, what its twin controls for) is in its
registration docstring: `src/vibe/tasks/<family>/config/g1/__init__.py`.
