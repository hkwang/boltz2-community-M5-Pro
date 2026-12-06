"""In-process loading must reproduce a one-worker DataLoader's RNG streams."""

import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from boltz.data.module.inferencev2 import _AsWorkerZeroDataset, _AsWorkerZeroLoader
from boltz.main import _in_process_loading
from boltz.model.layers.initialize import skip_trunc_normal_init, trunc_normal_init_


class _RandomDraws(Dataset):
    """Draws from every global RNG the way featurization can."""

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> dict:
        return {
            "torch": torch.randn(4),
            "numpy": torch.from_numpy(np.random.rand(4)),
            "python": torch.tensor([random.random() for _ in range(4)]),
        }


def _collect(loader):
    return [{k: v.clone() for k, v in batch.items()} for batch in loader]


@pytest.mark.parametrize("batch_size", [1, 3])
def test_matches_single_worker_loader(batch_size):
    torch.manual_seed(123)
    expected = _collect(DataLoader(_RandomDraws(), batch_size=batch_size, num_workers=1))
    after_worker_run = torch.randn(2)

    torch.manual_seed(123)
    loader = _AsWorkerZeroLoader(_AsWorkerZeroDataset(_RandomDraws()), batch_size=batch_size, num_workers=0)
    got = _collect(loader)
    after_in_process_run = torch.randn(2)

    assert len(got) == len(expected)
    for a, b in zip(expected, got):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    # The main-process CPU stream continues exactly as after a worker run.
    torch.testing.assert_close(after_worker_run, after_in_process_run, rtol=0, atol=0)


def test_dataset_requires_loader():
    with pytest.raises(RuntimeError):
        _AsWorkerZeroDataset(_RandomDraws())[0]


@pytest.mark.parametrize(
    ("workers", "records", "batch", "expected"),
    [(2, 1, 1, True), (2, 2, 2, True), (2, 2, 1, False), (0, 1, 1, False), (1, 0, 1, True)],
)
def test_in_process_loading_policy(workers, records, batch, expected):
    assert _in_process_loading(workers, records, batch) is expected


def test_skip_trunc_normal_init_is_scoped():
    w = torch.full((8, 8), 7.0)
    with skip_trunc_normal_init():
        trunc_normal_init_(w)
    assert torch.all(w == 7.0)
    trunc_normal_init_(w)
    assert not torch.all(w == 7.0)
