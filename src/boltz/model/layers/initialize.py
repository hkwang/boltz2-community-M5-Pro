"""Utility functions for initializing weights and biases."""

# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from scipy.stats import truncnorm


def _prod(nums):
    out = 1
    for n in nums:
        out = out * n
    return out


def _calculate_fan(linear_weight_shape, fan="fan_in"):
    fan_out, fan_in = linear_weight_shape

    if fan == "fan_in":
        f = fan_in
    elif fan == "fan_out":
        f = fan_out
    elif fan == "fan_avg":
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError("Invalid fan option")

    return f


# While set, trunc_normal_init_ leaves weights untouched. Drawing them with
# scipy's truncnorm takes several seconds for a full Boltz-2 model, and a
# strict checkpoint load then overwrites every one of them.
_skip_trunc_normal_init: ContextVar[bool] = ContextVar(
    "boltz_skip_trunc_normal_init", default=False
)


@contextmanager
def skip_trunc_normal_init() -> Iterator[None]:
    """Skip truncated-normal weight draws while building a model to be loaded.

    Only for constructing a model whose parameters are all about to be
    replaced by a strict ``load_state_dict`` (e.g. ``load_from_checkpoint``
    with ``strict=True``). The skipped draws use NumPy's global RNG, so the
    torch RNG stream, and hence seeded inference, is unchanged.
    """
    token = _skip_trunc_normal_init.set(True)
    try:
        yield
    finally:
        _skip_trunc_normal_init.reset(token)


def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):
    if _skip_trunc_normal_init.get():
        return
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    std = math.sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)
    size = _prod(shape)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
    samples = np.reshape(samples, shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device))


def lecun_normal_init_(weights):
    trunc_normal_init_(weights, scale=1.0)


def he_normal_init_(weights):
    trunc_normal_init_(weights, scale=2.0)


def glorot_uniform_init_(weights):
    torch.nn.init.xavier_uniform_(weights, gain=1)


def _overwritten(t) -> bool:
    """Constant fills of parameters are skipped under ``skip_trunc_normal_init``.

    They draw no random numbers, and the strict load overwrites every
    parameter; filling ~2 GB of fresh weights costs ~0.15 s in page faults.
    """
    return _skip_trunc_normal_init.get() and isinstance(t, torch.nn.Parameter)


def final_init_(weights):
    if _overwritten(weights):
        return
    with torch.no_grad():
        weights.fill_(0.0)


def gating_init_(weights):
    if _overwritten(weights):
        return
    with torch.no_grad():
        weights.fill_(0.0)


def bias_init_zero_(bias):
    if _overwritten(bias):
        return
    with torch.no_grad():
        bias.fill_(0.0)


def bias_init_one_(bias):
    if _overwritten(bias):
        return
    with torch.no_grad():
        bias.fill_(1.0)


def normal_init_(weights):
    torch.nn.init.kaiming_normal_(weights, nonlinearity="linear")


def ipa_point_weights_init_(weights):
    if _overwritten(weights):
        return
    with torch.no_grad():
        softplus_inverse_1 = 0.541324854612918
        weights.fill_(softplus_inverse_1)
