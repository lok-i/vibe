# architecture

<img src="media/approach.png" alt="the ViBe policy: frozen encoder -> extractor -> LoRA adapter on the frozen tracker">

```
 head cam ─► frozen encoder ─► kv_tokens (B, P, C) ───┐
                                                     ├─► extractor ─► z (128, LayerNorm)
 query groups: q_task_cmd · q_proprio · q_cls ───────┘                 │
                                                                       ▼
 augmentation (motion command) ──────────────────────────────────► adapter (LoRA)
                                                                       │ ΔW
 policy + tokenizer streams ────────────────────────────────────► frozen SONIC base ─► actions
```

| block | trains | notes |
|---|---|---|
| base | ✗ | SONIC whole-body tracker (mocke): tracks a reference motion |
| adapter | ✓ | LoRA on the base's decoder, zero-init, so the untrained policy IS the base (`play --agent initial`) |
| extractor | ✓ | cross-attention: one attention row per query group over the image tokens. A query steers *where to look*; its value never enters z |
| encoder | ✗ | Theia-tiny by default, computed env-side outside autograd. At the 112x63 head cam a stride-16 backbone gives P = 7x3 = 21 tokens |
| critic | ✓ | privileged (object / ball state, height scan); never deployed |

## observation groups

| group | contents | read by |
|---|---|---|
| `policy` · `tokenizer` | proprio history · future reference window (SONIC's contract) | base |
| `augmentation` | the motion command: per-body contact flags + root twist (dodge has none) | adapter |
| `kv_tokens` | encoder patch tokens | extractor K/V |
| `q_task_cmd` | the goal: up-face colour (repose), goal pose (uolm), root twist (perloco) | extractor query |
| `q_proprio` · `q_cls` | single-frame proprio · the encoder's global token | extractor query |
| `camera` | raw RGB (`ImgRgb` only) | CNN |
| `critic` | privileged full state | critic |
| `prediction_target` · `prediction_conditioning` | aux target · aux conditioning (`Sfd`, `Lfd`) | predictor, train only |

A trainable block's input is a whole obs group, named in the cfg, never a slice. A new
vision stack is one `EXTRACTOR_CFGS` entry in `vibe.core.rl`, with no rsl_rl change.

## aux objectives (repose)

| | `-Sfd` · StateFdAux | `-Lfd` · LatentFdAux |
|---|---|---|
| predicts, K = 10 steps | object state + up-face colour + task-reward rates + hand contact force | z, against an EMA target |
| loss | L1 on the normalized target | MSE on the LayerNorm'd latent |

Both train the extractor after every PPO minibatch; the predictor is dropped at deploy.
Targets are ego-observable (base frame, hands only) and the conditioning holds no object
state, so the object half of the target is reachable only through the image.

## render domain

| per env, training only | under `play` |
|---|---|
| camera mount, ±2 cm / ±2° | off |
| sun direction, ~14° cone | off |
| floor colour from a 16-entry palette; raised terrain draws a colour ≥ 100 rgb apart | pinned to one slate "stage" colour, the same for every task |
| repose's cube face→colour permutation (the task channel, not a domain) | kept |

`assert_play_is_clean` fails a play cfg build if vibe added any training domain to it.

The policy's frames come from mujoco-warp's batch ray renderer, native Warp by
default or OptiX per run (`--env.render-backend`). Raycast sensors share the cameras'
context, so PerLoco's critic scanner traces with the same backend. OptiX sensing runs
outside CUDA graph capture; physics graphs stay captured. The interactive viewer is
independent of this selection.

- `texture > mat_rgba > geom_rgba`, so recolouring needs the texture gone (`flat_floor`);
- alpha is not rendered, so a translucent object renders opaque;
- native per-world light intensity, material parameters and texture selection
  are available through opt-in `visual_dr` flags. Plane-floor textures are
  separate from object materials; Repose's semantic face colours remain intact.

Camera extrinsics use native `dr.cam_pos` / `dr.cam_quat` behind the saved-config
compatible `rand_cam_extrinsics` wrapper. Direction DR already used mjlab;
palette and task-label randomizers stay custom. Added DR is training-only, and
switching an option off restores the pre-DR floor and camera texturing exactly.

## ownership

| ORCS (shared control and simulator) | ViBe (vision) |
|---|---|
| `mjlab_core.patch`: scalar-first poses, viewer transforms and exit, determinism flag, CLI overrides, sensor warmup, saved reward imports | `mjlab_rendering.patch`: camera backend, OptiX capture boundary, env-origin forwarding |
| G1 mechanics (upstream coupled ankle stops excluded; compiled-model contract) | `mujoco_warp_optix.patch`: OptiX world cells cover translated origins |
| CCD cap, multi-clip gate, `--agent initial`, viewer theme, mesh warning | visual DR, encoders, extractor/adapter, Repose, export, attention viewer |
| task mechanics, data roster API, release evaluation | `--env.render-backend` on train/play/export, `vibe-evaluate-release` |

## simulator API notes

| API or behaviour | on this stack |
|---|---|
| recompute after a manual model edit | `env.sim.recompute_constants(mujoco_warp.SetConstGroup ...)`; combine flags with `\|`, and expand per-world fields through the event manager first |
| geom/site world rotation | scalar-first `geom_xquat` / `site_xquat` |
| solver layout | `env.sim.wp_model.is_sparse` |
| capacity | `nacon`/`naconmax` are totals across worlds; `nefc`/`njmax` per world |
| observation noise | disabled corruption strips noise from the manager's copy, not the task config |
| image-feature cache | keyed by step/buffer; manual state writes must clear `image_feature._FWD` |
| `TactileSensor.taxel_pos_w()` | still reads the removed `geom_xmat`; unused by ViBe |
