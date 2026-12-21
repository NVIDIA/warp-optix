# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from warp_optix._src.pathtracing.environment_map import _build_alias_table


@pytest.mark.parametrize("size", [7, 4096])
def test_alias_table_reproduces_importance_distribution(size):
    importance = np.random.default_rng(size).random(size) ** 4
    importance[::5] = 0.0
    alias, q = _build_alias_table(importance, float(importance.sum()))

    # Texel i keeps probability q[i] / size and receives (1 - q[j]) / size from every j aliased to it.
    others = alias != np.arange(size)
    selected = q.astype(np.float64)
    np.add.at(selected, alias[others], 1.0 - q[others].astype(np.float64))
    np.testing.assert_allclose(selected / size, importance / importance.sum(), atol=1e-5)


def test_non_finite_and_negative_texels_do_not_poison_sampling(monkeypatch):
    from warp_optix._src.pathtracing.environment_map import EnvironmentMap  # noqa: PLC0415

    captured = {}
    env = EnvironmentMap()
    monkeypatch.setattr(env, "_upload_to_gpu", lambda accel: captured.setdefault("accel", accel))
    pixels = np.ones((4, 8, 3), dtype=np.float32)
    pixels[0, 0] = np.nan
    pixels[1, 1] = np.inf
    pixels[2, 2] = -5.0

    assert env.load_from_array(pixels)

    assert np.all(np.isfinite(env.pixels))
    assert np.all(env.pixels[..., :3] >= 0.0)
    assert np.isfinite(env.integral) and env.integral > 0.0
    for field in ("q", "pdf"):
        assert np.all(np.isfinite(captured["accel"][field]))
    assert np.all(captured["accel"]["pdf"] >= 0.0)
