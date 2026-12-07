"""Faster model loading: deferred initialization draws and bulk device moves.

Building a model before a strict ``load_state_dict`` draws ~5e8 numbers from
the global CPU torch RNG (default ``nn.Linear`` initialization) only to
overwrite them. Seeded featurization later continues from that RNG stream, so
the draws cannot simply be dropped. ``count_init_draws`` skips them while
counting, and ``DeferredDraws`` advances a copy of the generator by the same
count on a background thread; ``finish()`` installs the advanced state, which
is bit-identical to the state a normal construction would leave.

``bulk_to_device`` moves a module's parameters and buffers in a few large
copies instead of one host-to-device copy per tensor (5k tensors on MPS).

``checkpoint_to_device`` makes Lightning's ``load_from_checkpoint`` unpickle
only checkpoint metadata (``map_location="meta"`` records each storage's file
offset), copy the state-dict byte span of the file to the device in one
transfer, and assign device views as the module's weights (no CPU copy of
the weights and no per-tensor host-to-device copies).
"""

from __future__ import annotations

import contextlib
import mmap
import os
import threading
import warnings
from typing import Optional

import torch

_CHUNK = 1 << 24  # floats per replay draw (64 MiB scratch)


class count_init_draws:  # noqa: N801
    """Context manager: construct a module without its CPU RNG draws.

    Skips in-place ``uniform_``/``normal_`` draws that consume exactly one
    32-bit output of the global CPU generator per element: float32,
    contiguous, default generator (``normal_`` also needs >= 16 elements, its
    vectorized path); every other call runs normally. After exit, ``draws``
    is the number of skipped outputs and ``ok`` is False if anything else
    consumed the global CPU generator (then the skipped draws cannot be
    replayed in order and the caller must rebuild normally).

    Patches the two ``torch.Tensor`` methods for the duration (not
    thread-safe against concurrent draws elsewhere in the process).
    """

    def __enter__(self) -> count_init_draws:
        self.state = torch.random.get_rng_state()
        self.draws = 0
        self._orig = (torch.Tensor.uniform_, torch.Tensor.normal_)
        uniform, normal = self._orig

        def skippable(t: torch.Tensor, generator: Optional[torch.Generator]) -> bool:
            return (
                generator is None
                and t.device.type == "cpu"
                and t.dtype == torch.float32
                and t.is_contiguous()
                and not torch.overrides.has_torch_function((t,))
            )

        def uniform_(t, *args, generator=None, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
            if skippable(t, generator):
                self.draws += t.numel()
                return t
            return uniform(t, *args, generator=generator, **kw)

        def normal_(t, *args, generator=None, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
            if skippable(t, generator) and t.numel() >= 16:  # noqa: PLR2004
                self.draws += t.numel()
                return t
            return normal(t, *args, generator=generator, **kw)

        torch.Tensor.uniform_, torch.Tensor.normal_ = uniform_, normal_
        return self

    def __exit__(self, *exc) -> None:  # noqa: ANN002
        torch.Tensor.uniform_, torch.Tensor.normal_ = self._orig
        self.ok = torch.equal(torch.random.get_rng_state(), self.state)


def advance_cpu_rng(state: torch.Tensor, draws: int) -> torch.Tensor:
    """The CPU generator state after ``draws`` float32 uniform draws from ``state``."""
    g = torch.Generator()
    g.set_state(state)
    buf = torch.empty(min(draws, _CHUNK))
    left = draws
    while left:
        n = min(left, _CHUNK)
        buf[:n].uniform_(generator=g)
        left -= n
    return g.get_state()


class DeferredDraws:
    """Advance the global CPU RNG by ``draws`` on a background thread.

    The global generator must not be used until ``finish()``; ``finish``
    checks that it was not and then installs the advanced state.
    """

    def __init__(self, state: torch.Tensor, draws: int) -> None:
        self.state = state
        self.result: Optional[torch.Tensor] = None
        self.error: Optional[BaseException] = None

        def run() -> None:
            try:
                self.result = advance_cpu_rng(state, draws)
            except BaseException as e:  # noqa: BLE001
                self.error = e

        self.thread = threading.Thread(target=run, name="boltz-rng-replay", daemon=True)
        self.thread.start()

    def finish(self) -> None:
        self.thread.join()
        if self.error is not None:
            raise self.error
        if not torch.equal(torch.random.get_rng_state(), self.state):
            msg = "global CPU RNG was used while model-init draws were deferred"
            raise RuntimeError(msg)
        torch.random.set_rng_state(self.result)


_pending: Optional[DeferredDraws] = None
_early: Optional[tuple] = None  # (key, draws, DeferredDraws) started before the model is built


def _count_file(cache_dir) -> "os.PathLike":  # noqa: ANN001
    import pathlib

    return pathlib.Path(cache_dir) / "init_draws.json"


def prestart(cache_dir, key: str) -> None:  # noqa: ANN001
    """Start replaying the draw count recorded for ``key`` from the current CPU RNG state.

    Only a head start: ``defer_counted`` adopts it if the model build later starts from the same state and
    counts the same number of draws, and otherwise discards it, so a stale record changes nothing but time.
    """
    import json

    global _early  # noqa: PLW0603
    _early = None
    try:
        draws = int(json.loads(_count_file(cache_dir).read_text())[key])
    except Exception:  # noqa: BLE001
        return
    _early = (key, draws, DeferredDraws(torch.random.get_rng_state(), draws))


def defer_counted(state: torch.Tensor, draws: int, cache_dir=None, key: Optional[str] = None) -> None:  # noqa: ANN001
    """``defer(state, draws)``, reusing a matching ``prestart`` replay; records the count for ``key``."""
    global _early, _pending  # noqa: PLW0603
    early, _early = _early, None
    if early is not None and early[0] == key and early[1] == draws and torch.equal(early[2].state, state):
        finish_pending()
        _pending = early[2]
    else:
        defer(state, draws)
    if cache_dir is not None and key is not None and (early is None or early[1] != draws):
        import json

        f = _count_file(cache_dir)
        try:
            d = json.loads(f.read_text()) if f.exists() else {}
            d[key] = draws
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            tmp.replace(f)
        except Exception:  # noqa: BLE001, S110
            pass  # the record is only a head start


def defer(state: torch.Tensor, draws: int) -> None:
    """Start replaying ``draws`` from ``state``; see ``finish_pending``."""
    global _pending  # noqa: PLW0603
    finish_pending()
    _pending = DeferredDraws(state, draws)


def finish_pending() -> None:
    """Install the RNG state of a deferred replay, if one is pending."""
    global _pending  # noqa: PLW0603
    p, _pending = _pending, None
    if p is not None:
        p.finish()


@torch.no_grad()
def bulk_to_device(module: torch.nn.Module, device: torch.device, chunk_bytes: int = 256 << 20) -> None:
    """Move CPU parameters and buffers of ``module`` to ``device`` in large copies.

    Values are copied exactly; every tensor gets its own (contiguous) device
    storage, as with ``module.to``. Non-contiguous tensors are left for the
    caller's ``module.to``.
    """
    def eligible(t: Optional[torch.Tensor]) -> bool:
        return t is not None and t.device.type == "cpu" and t.is_contiguous()

    tensors: dict[int, torch.Tensor] = {}  # shared tensors are moved once
    for m in module.modules():
        for t in (*m._parameters.values(), *m._buffers.values()):
            if eligible(t):
                tensors.setdefault(id(t), t)
    moved: dict[int, torch.Tensor] = {}
    by_dtype: dict[torch.dtype, list] = {}
    for t in tensors.values():
        by_dtype.setdefault(t.dtype, []).append(t)
    for dtype, ts in by_dtype.items():
        esize = torch.empty((), dtype=dtype).element_size()
        i = 0
        while i < len(ts):
            group, size = [], 0
            while i < len(ts) and (not group or size + ts[i].numel() * esize <= chunk_bytes):
                group.append(ts[i])
                size += ts[i].numel() * esize
                i += 1
            staging = torch.cat([t.reshape(-1) for t in group]).to(device)
            dst, src, off = [], [], 0
            for t in group:
                d = torch.empty(t.shape, dtype=dtype, device=device)
                dst.append(d)
                src.append(staging[off : off + t.numel()].view(t.shape))
                off += t.numel()
                moved[id(t)] = d
            torch._foreach_copy_(dst, src)
    for m in module.modules():
        for p in m._parameters.values():
            if p is not None and id(p) in moved:
                p.data = moved[id(p)]
        for name, b in m._buffers.items():
            if b is not None and id(b) in moved:
                m._buffers[name] = moved[id(b)]


def _state_dict_to_device(path: str, state_dict: dict, device: torch.device, chunk_bytes: int = 256 << 20) -> bool:
    """Replace meta tensors of ``state_dict`` (loaded with map_location="meta") by device tensors.

    Each tensor gets its own contiguous device storage (as a copying
    ``load_state_dict`` + ``module.to`` would give); the bytes come straight
    from the file in a few large host-to-device copies.
    """
    metas = [(k, v) for k, v in state_dict.items() if isinstance(v, torch.Tensor)]
    if not metas or not all(v.is_meta and v.is_contiguous() for _, v in metas):
        return False
    size = os.path.getsize(path)
    items = []
    for k, v in metas:
        st = v.untyped_storage()
        off = st._checkpoint_offset + v.storage_offset() * v.element_size()
        nbytes = v.numel() * v.element_size()
        if st._checkpoint_offset % 64 or off + nbytes > size:
            return False
        items.append((off, nbytes, k, v))
    items.sort(key=lambda x: x[0])
    out = {}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        buf = memoryview(mm)
        try:
            i = 0
            while i < len(items):
                start = items[i][0]
                group = [items[i]]
                end = start + items[i][1]
                i += 1
                while i < len(items) and max(end, items[i][0] + items[i][1]) - start <= chunk_bytes:
                    group.append(items[i])
                    end = max(end, items[i][0] + items[i][1])
                    i += 1
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # read-only buffer; only read
                    staging = torch.frombuffer(buf[start:end], dtype=torch.uint8).to(device)
                dst, src = [], []
                for off, nbytes, k, v in group:
                    d = torch.empty(v.shape, dtype=v.dtype, device=device)
                    dst.append(d)
                    src.append(staging[off - start : off - start + nbytes].view(v.dtype).view(v.shape))
                    out[k] = d
                torch._foreach_copy_(dst, src)
            del staging, src
            if device.type == "mps":
                torch.mps.synchronize()  # copies must finish before the mapping closes
                torch.mps.empty_cache()  # return the staging chunks
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
        finally:
            buf.release()
    state_dict.update(out)
    return True


@contextlib.contextmanager
def checkpoint_to_device(model_cls: type, device: torch.device):  # noqa: ANN201
    """Within: ``model_cls.load_from_checkpoint(<local file>)`` puts the state dict on ``device``.

    Values are the checkpoint's bytes, unchanged. Checkpoint tensors outside
    the state dict stay on the meta device. Falls back to the normal load
    when the file is not local or its layout is unexpected.
    """
    import pytorch_lightning.core.saving as saving

    orig_load = saving.pl_load
    had_lsd = "load_state_dict" in model_cls.__dict__
    orig_lsd = model_cls.load_state_dict
    direct = []

    def pl_load(path, map_location=None, weights_only=None):  # noqa: ANN001, ANN202
        if isinstance(path, (str, os.PathLike)) and not str(path).startswith("http") and os.path.isfile(path):
            ck = torch.load(path, map_location="meta", weights_only=weights_only)
            if isinstance(ck, dict) and isinstance(ck.get("state_dict"), dict):
                if _state_dict_to_device(os.fspath(path), ck["state_dict"], device):
                    direct.append(True)
                    return ck
        return orig_load(path, map_location=map_location, weights_only=weights_only)

    def load_state_dict(self, state_dict, strict=True, assign=False):  # noqa: ANN001, ANN202, FBT002
        if direct:
            own = self.state_dict(keep_vars=True)
            for k, v in state_dict.items():
                cur = own.get(k)
                if isinstance(v, torch.Tensor) and cur is not None and cur.dtype != v.dtype:
                    state_dict[k] = v.to(cur.dtype)  # what a copying load would store
            assign = True
        return orig_lsd(self, state_dict, strict=strict, assign=assign)

    saving.pl_load = pl_load
    model_cls.load_state_dict = load_state_dict
    try:
        yield
    finally:
        saving.pl_load = orig_load
        if had_lsd:
            model_cls.load_state_dict = orig_lsd
        else:
            del model_cls.load_state_dict
