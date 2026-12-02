# Camera rendering patches

ViBe's lock applies ORCS's `mjlab_core.patch`, then `mjlab_rendering.patch`.
The overlay selects Warp or OptiX cameras, runs OptiX sensing outside CUDA graph
capture, and passes environment origins into rendering bounds. Unsupported
mixed camera/raycast contexts fail explicitly; PerLoco remains Warp-only.

`mujoco_warp_optix.patch` reserves disjoint OptiX cells for translated worlds
without changing the physics model or camera clipping. Its GPU regression
compares Warp and OptiX images and segmentation at separated world origins.

Setup verifies the composed patches. These are source overlays against the
exact upstream revisions in `deps.lock`, not separate simulator releases.
Upstream Apache-2.0 attribution is in [third-party notices](../THIRD_PARTY_NOTICES.md).
