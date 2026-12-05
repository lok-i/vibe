"""Options for the opt-in GPU tests (`pytest tests/gpu`); CPU tests ignore them."""

from types import SimpleNamespace

import pytest


def pytest_addoption(parser):
    gpu = parser.getgroup("vibe-gpu", "ViBe GPU tests (pytest tests/gpu)")
    gpu.addoption("--render-backend", choices=("warp", "optix"), default="warp")
    gpu.addoption("--num-envs", type=int, default=6, help="Worlds per smoke environment")
    gpu.addoption("--repeat-task", default="Vibe-Dodge-ConeFast-ImgFeat-Ext")
    gpu.addoption("--repeat-envs", type=int, default=16)
    gpu.addoption("--repeat-steps", type=int, default=200)
    gpu.addoption("--ppo-iterations", type=int, default=2)
    gpu.addoption("--jacobian", choices=("auto", "dense", "sparse"), default="auto",
                  help="Explicit solver-layout condition; never a fallback")
    gpu.addoption("--graphs", choices=("on", "off"), default="on")
    gpu.addoption("--parity-envs", type=int, default=27,
                  help="Worlds per Warp/OptiX parity scene (27 = all OmRe tiles x 3)")
    gpu.addoption("--benchmark", action="store_true", help="Also run the timing test")
    gpu.addoption("--benchmark-deterministic", action="store_true",
                  help="Time with deterministic physics (default off)")


@pytest.fixture(scope="session")
def gpu(request):
    """Run options; explicit GPU selection fails loudly when CUDA is missing."""
    import torch

    if not torch.cuda.is_available():
        pytest.fail("tests/gpu needs a CUDA device; none is visible.")
    option = request.config.getoption
    return SimpleNamespace(
        backend=option("--render-backend"), num_envs=option("--num-envs"),
        repeat_task=option("--repeat-task"), repeat_envs=option("--repeat-envs"),
        repeat_steps=option("--repeat-steps"), ppo_iterations=option("--ppo-iterations"),
        jacobian=option("--jacobian"), graphs=option("--graphs"),
        parity_envs=option("--parity-envs"), benchmark=option("--benchmark"),
        benchmark_deterministic=option("--benchmark-deterministic"))
