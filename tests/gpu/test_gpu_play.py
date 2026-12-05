"""`play` (Viser, 24 steps) and `export-agent --release`, each in a fresh process.

    pytest tests/gpu/test_gpu_play.py [--render-backend optix]
"""

import subprocess
import sys
from pathlib import Path

import pytest

TASKS = (
    "Vibe-Repose-BigCubeFloor-ImgFeat-Ext",
    "Vibe-Uolm-ImgFeat-Ext",
    "Vibe-Dodge-ConeFast-ImgFeat-Ext",
    "Vibe-PerLoco-Grail-ImgFeat-Ext",
    "Vibe-PerLoco-OmRe-ImgFeat-Ext",
)
_PLAY = """
import sys
import mjlab
import mjlab.scripts.play as play
from mjlab.viewer.base import BaseViewer

run = BaseViewer.run
def bounded(self, *a, **kw):
    run(self, num_steps=24)
    assert self._last_error is None, self._last_error
    assert self._step_count >= 24, self._step_count
    print("PLAY_PASS", self._step_count, flush=True)
BaseViewer.run = bounded
sys.argv = ["play", *sys.argv[1:]]
play.main()
"""


def _backend(gpu) -> list[str]:
    return ["--env.render-backend", gpu.backend] if gpu.backend != "warp" else []


def _run(argv: list[str]) -> str:
    done = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


@pytest.mark.parametrize("task, agent", [(t, "release") for t in TASKS] + [(TASKS[0], "initial")])
def test_viser_play_steps(gpu, task, agent):
    out = _run([sys.executable, "-c", _PLAY, task, "--agent", agent, "--viewer", "viser",
                "--num-envs", "1", *_backend(gpu)])
    assert "PLAY_PASS" in out


def test_export_release_passes_its_gate(gpu, tmp_path):
    exporter = Path(sys.executable).with_name("export-agent")
    out = _run([str(exporter), TASKS[0], "--release", "--output-dir", str(tmp_path),
                *_backend(gpu)])
    print(*(line for line in out.splitlines() if line.startswith("[export]")), sep="\n")
    assert list(tmp_path.glob("*.onnx")), out[-2000:]
