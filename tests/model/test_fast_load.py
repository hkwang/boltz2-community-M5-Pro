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
