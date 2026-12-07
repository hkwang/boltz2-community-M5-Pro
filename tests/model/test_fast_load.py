import pytest
import torch
from torch import nn

from boltz.model import fast_load


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(37, 64)
        self.b = nn.Linear(64, 3, bias=False)
        self.tied = nn.Linear(64, 64)
        self.tied2 = nn.Linear(64, 64)
        self.tied2.weight = self.tied.weight  # shared parameter
        self.emb = nn.Embedding(11, 64)  # normal_ init
        self.register_buffer("buf", torch.arange(5.0))
        self.register_buffer("nonpersistent", torch.tensor(0.0), persistent=False)


class _NetOtherDraw(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(16, 16)
        self.p = nn.Parameter(torch.randn(4, 4))  # not an in-place draw


class _NetSmallNormal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(16, 16)
        nn.init.normal_(self.a.bias[:8])  # < 16 elements: not skippable


def test_deferred_draws_reproduce_rng_state() -> None:
    torch.manual_seed(1234)
    ref = _Net()
    ref_state = torch.random.get_rng_state()
    ref_next = torch.rand(7)

    torch.manual_seed(1234)
    with fast_load.count_init_draws() as count:
        net = _Net()
    assert count.ok
    assert count.draws > 0
    fast_load.defer(count.state, count.draws)
    fast_load.finish_pending()
    assert torch.equal(torch.random.get_rng_state(), ref_state)
    assert torch.equal(torch.rand(7), ref_next)
    assert torch.equal(net.buf, ref.buf)


@pytest.mark.parametrize("cls", [_NetOtherDraw, _NetSmallNormal])
def test_other_draws_are_detected(cls) -> None:  # noqa: ANN001
    torch.manual_seed(0)
    with fast_load.count_init_draws() as count:
        cls()
    assert not count.ok
    # Methods are restored.
    t = torch.empty(32)
    torch.manual_seed(0)
    s = torch.random.get_rng_state()
    t.uniform_()
    assert not torch.equal(torch.random.get_rng_state(), s)


def test_finish_detects_rng_use_while_pending() -> None:
    torch.manual_seed(0)
    with fast_load.count_init_draws() as count:
        _Net()
    fast_load.defer(count.state, count.draws)
    torch.rand(3)  # illegal use of the global generator
    with pytest.raises(RuntimeError, match="deferred"):
        fast_load.finish_pending()


def test_advance_matches_chunked_draws() -> None:
    torch.manual_seed(5)
    s = torch.random.get_rng_state()
    for n in (1, 17, 1000):
        torch.empty(n).uniform_()
    want = torch.random.get_rng_state()
    assert torch.equal(fast_load.advance_cpu_rng(s, 1018), want)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_bulk_to_device_matches_to() -> None:
    torch.manual_seed(0)
    net = _Net()
    want = {k: v.clone() for k, v in net.state_dict().items()}
    fast_load.bulk_to_device(net, torch.device("mps"), chunk_bytes=4096)
    assert net.tied2.weight is net.tied.weight
    assert all(p.device.type == "mps" for p in net.parameters())
    assert all(b.device.type == "mps" for b in net.buffers())
    got = net.state_dict()
    assert set(got) == set(want)
    for k in want:
        assert torch.equal(got[k].cpu(), want[k]), k
    assert net.nonpersistent.device.type == "mps"
    net.to("mps")  # no-op afterwards


def _build_deferred(tmp_path, key):  # noqa: ANN001, ANN202
    with fast_load.count_init_draws() as count:
        _Net()
    fast_load.defer_counted(count.state, count.draws, tmp_path, key)
    fast_load.finish_pending()
    return count.draws


def test_prestart_adopts_matching_record(tmp_path) -> None:  # noqa: ANN001
    torch.manual_seed(7)
    _Net()
    want = torch.random.get_rng_state()

    torch.manual_seed(7)
    fast_load.prestart(tmp_path, "k")  # no record yet: no head start
    assert fast_load._early is None
    draws = _build_deferred(tmp_path, "k")
    assert torch.equal(torch.random.get_rng_state(), want)

    torch.manual_seed(7)
    fast_load.prestart(tmp_path, "k")
    assert fast_load._early is not None and fast_load._early[1] == draws
    early = fast_load._early[2]
    _build_deferred(tmp_path, "k")
    assert fast_load._pending is None
    assert early.result is not None  # the head-start replay was the one installed
    assert torch.equal(torch.random.get_rng_state(), want)


def test_prestart_stale_record_is_discarded(tmp_path) -> None:  # noqa: ANN001
    import json

    (tmp_path / "init_draws.json").write_text(json.dumps({"k": 12345}))
    torch.manual_seed(3)
    _Net()
    want = torch.random.get_rng_state()
    torch.manual_seed(3)
    fast_load.prestart(tmp_path, "k")
    draws = _build_deferred(tmp_path, "k")
    assert torch.equal(torch.random.get_rng_state(), want)
    assert json.loads((tmp_path / "init_draws.json").read_text())["k"] == draws

    # head start from a different RNG state (seed changed after prestart): discarded too
    torch.manual_seed(3)
    fast_load.prestart(tmp_path, "k")
    torch.manual_seed(3)
    torch.rand(1)
    _Net_state = torch.random.get_rng_state()
    with fast_load.count_init_draws() as count:
        _Net()
    fast_load.defer_counted(count.state, count.draws, tmp_path, "k")
    fast_load.finish_pending()
    torch.random.set_rng_state(_Net_state)
    _Net()
    assert torch.equal(fast_load.advance_cpu_rng(_Net_state, count.draws), torch.random.get_rng_state())


class _Ckpt(__import__("pytorch_lightning").LightningModule):
    def __init__(self, width: int = 24) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.a = torch.nn.Linear(width, 40)
        self.b = torch.nn.Sequential(torch.nn.LayerNorm(40), torch.nn.Linear(40, 7, bias=False))
        self.register_buffer("scale", torch.arange(5.0))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
@pytest.mark.parametrize("chunk", [256 << 20, 1 << 10])
def test_checkpoint_to_device_matches_normal_load(tmp_path, chunk, monkeypatch):
    import pytorch_lightning as pl

    torch.manual_seed(0)
    src = _Ckpt(width=24)
    with torch.no_grad():
        for p in src.parameters():
            p.normal_()
    path = tmp_path / "m.ckpt"
    torch.save(
        {"state_dict": src.state_dict(), "pytorch-lightning_version": pl.__version__,
         "hyper_parameters": dict(src.hparams)},
        path,
    )
    ref = _Ckpt.load_from_checkpoint(path, strict=True).to("mps")
    orig = fast_load._state_dict_to_device
    monkeypatch.setattr(
        fast_load, "_state_dict_to_device", lambda p, sd, d: orig(p, sd, d, chunk_bytes=chunk)
    )
    with fast_load.checkpoint_to_device(_Ckpt, torch.device("mps")):
        got = _Ckpt.load_from_checkpoint(path, strict=True)
    assert "load_state_dict" not in _Ckpt.__dict__  # patch removed
    ref_sd, got_sd = ref.state_dict(), got.state_dict()
    assert ref_sd.keys() == got_sd.keys()
    ptrs = set()
    for k, v in got_sd.items():
        assert v.device.type == "mps", k
        assert torch.equal(v.cpu(), ref_sd[k].cpu()), k
        ptrs.add(v.untyped_storage().data_ptr())
        assert v.untyped_storage().nbytes() == v.numel() * v.element_size()  # own storage
    assert len(ptrs) == len(got_sd)
    assert all(isinstance(p, torch.nn.Parameter) for p in got.parameters())
