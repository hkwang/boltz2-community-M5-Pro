"""Warm `boltz serve` process: protocol, environment check and cold-run equivalence."""

import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from boltz import main as boltz_main
from boltz import serve


def _launch(args, env, **kw):
    code = "import sys; from boltz.serve import launch; sys.argv[0] = 'boltz'; launch()"
    return subprocess.run([sys.executable, "-c", code, *args], env=env, **kw)


@pytest.fixture
def server(tmp_path):
    sock = Path(f"/tmp/boltz-test-{os.getpid()}-{time.monotonic_ns()}.sock")  # short AF_UNIX path
    env = {k: v for k, v in os.environ.items() if k != serve.SERVER_ENV_VAR}
    code = "import sys; from boltz.serve import launch; sys.argv[0] = 'boltz'; launch()"
    proc = subprocess.Popen(
        [sys.executable, "-c", code, "serve", "--socket", str(sock)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    deadline = time.monotonic() + 120
    while not sock.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail(f"server did not start: {proc.stdout.read().decode()}")
        time.sleep(0.1)
    yield sock, env
    proc.terminate()
    proc.wait(timeout=60)
    assert not sock.exists()


def test_request_round_trip_and_environment_check(server, tmp_path):
    sock, env = server
    env = {**env, serve.SERVER_ENV_VAR: str(sock)}
    out = _launch(["predict", "--help"], env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert "Usage: boltz predict" in out.stdout

    out = _launch(["predict", "missing.yaml"], env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode != 0
    assert "missing.yaml" in out.stderr

    bad = {**env, "BOLTZ_MPS_PRECISION": "bf16-mixed"}
    out = _launch(["predict", "--help"], bad, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 2
    assert "BOLTZ_MPS_PRECISION" in out.stderr


def test_launcher_reports_missing_server(tmp_path):
    env = {**os.environ, serve.SERVER_ENV_VAR: str(tmp_path / "none.sock")}
    out = _launch(["predict", "--help"], env, capture_output=True, text=True)
    assert out.returncode == 1
    assert "no boltz server is listening" in out.stderr


class _Model:
    loads = 0

    @classmethod
    def load_from_checkpoint(cls, checkpoint, strict, **kwargs):  # noqa: ARG003
        cls.loads += 1
        torch.randn(7)  # model construction draws from the CPU RNGs
        np.random.rand(3)
        random.random()
        return cls()


def _after_load(seed, cached):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = boltz_main._load_model(_Model, cached, x=1)
    return model, (torch.rand(4), np.random.rand(2), random.random())


def test_model_cache_replays_rng(monkeypatch, tmp_path):
    ckpt = tmp_path / "m.ckpt"
    ckpt.write_bytes(b"0")
    monkeypatch.setattr(boltz_main, "_MODEL_CACHE", None)
    cold = {seed: _after_load(seed, ckpt)[1] for seed in (0, 1)}
    _Model.loads = 0

    boltz_main.enable_model_cache()
    first, rng = _after_load(0, ckpt)
    again, rng2 = _after_load(0, ckpt)
    assert again is first and _Model.loads == 1
    other, rng3 = _after_load(1, ckpt)  # unseen RNG state: loads to replay it, keeps the model
    assert other is first and _Model.loads == 2
    for got, seed in ((rng, 0), (rng2, 0), (rng3, 1), (_after_load(1, ckpt)[1], 1)):
        torch.testing.assert_close(got[0], cold[seed][0], rtol=0, atol=0)
        np.testing.assert_array_equal(got[1], cold[seed][1])
        assert got[2] == cold[seed][2]
    assert _Model.loads == 2


def _draw(path):
    return f"{path}:{random.random():.6f}:{np.random.rand():.6f}:{torch.rand(1).item():.6f}"


def test_fresh_process_inputs_matches_sequential(capsys):
    torch.manual_seed(3)
    np.random.seed(3)
    random.seed(3)
    expected = boltz_main._process_sequentially(_draw, ["a", "b"])
    after = boltz_main._rng_states()

    torch.manual_seed(3)
    np.random.seed(3)
    random.seed(3)
    runner = serve._FreshProcessInputs()
    try:
        assert runner(_draw, ["a", "b"]) == expected
    finally:
        runner.close()
    assert boltz_main._rng_key(boltz_main._rng_states()) == boltz_main._rng_key(after)
    assert "100%" in capsys.readouterr().err  # the worker's progress bar is relayed
