"""vibe's public model release — orcs's verified downloader over vibe's own manifest.

The manifest is ``vibe/release.json`` (schema ``vibe.release.v1``, repo
``lkrajan/vibe``); checkpoints cache under ``~/.cache/vibe/releases/<revision>``,
moved by ``VIBE_RELEASE_ROOT``. The download/verify logic is orcs's, parameterized
by package (``orcs.release``), never copied. ``play <task> --agent release`` reaches
here through ``core._mjlab_compat``.

    vibe-download-released-models [TASK ...] [--list] [--force]
    vibe-evaluate-release [TASK] [--num-envs N]   # returns vs `release_returns.json`

Evaluation is orcs's too (`orcs-evaluate-release`), over vibe's manifest and reference.
"""

from __future__ import annotations

from functools import partial

from orcs import release as _release
from orcs.cli import download_released_models as _cli
from orcs.cli import evaluate_release as _evaluate

PACKAGE = "vibe"

release_manifest = partial(_release.release_manifest, PACKAGE)
released_model_ids = partial(_release.released_model_ids, PACKAGE)
ensure_released_model = partial(_release.ensure_released_model, package=PACKAGE)
main = partial(_cli.main, PACKAGE)


def _set_render_backend(backend: str, cfg) -> None:
    from vibe.core.env_cfgs import VibeEnvironmentOverrides

    VibeEnvironmentOverrides(render_backend=backend).apply_to(cfg)


def evaluate_release(argv=None) -> None:
    """`orcs-evaluate-release` over vibe's release; `--render-backend` picks the renderer."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--render-backend", choices=("warp", "optix"))
    known, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    configure = (None if known.render_backend is None
                 else partial(_set_render_backend, known.render_backend))
    _evaluate.main(rest, package=PACKAGE, configure=configure)


if __name__ == "__main__":
    main()
