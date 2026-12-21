# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sampling and evaluating a BSDF must agree on the density and value of every sampled direction.

MIS combines light samples (weighted by the evaluated PDF) with BSDF samples
(weighted by the sampled PDF), so any disagreement biases the image.
"""

import numpy as np
import pytest
import warp as wp
from warp_optix._src.pathtracing import pathtracing_warp_kernels as pwk

COUNT = 4096


@wp.kernel(enable_backward=False)
def _sample_then_evaluate(
    to_eye: wp.vec3,
    tilt: float,
    nc: wp.vec3,
    roughness: float,
    metallic: float,
    ior1: float,
    ior2: float,
    transmission: float,
    clearcoat: float,
    thin: int,
    seed: int,
    sampled_pdf: wp.array(dtype=float),
    evaluated_pdf: wp.array(dtype=float),
    ratio: wp.array(dtype=wp.vec2),
    event: wp.array(dtype=int),
):
    i = wp.tid()
    state = wp.rand_init(seed, i)
    xi0 = wp.randf(state)
    xi1 = wp.randf(state)
    xi2 = wp.randf(state)
    # The shading normal may be tilted away from the geometric normal Ng = +z.
    ng = wp.vec3(0.0, 0.0, 1.0)
    n = wp.vec3(wp.sin(tilt), 0.0, wp.cos(tilt))
    t = wp.vec3(wp.cos(tilt), 0.0, -wp.sin(tilt))
    b = wp.vec3(0.0, 1.0, 0.0)
    white = wp.vec3(1.0)
    s = pwk._bsdf_sample(
        to_eye, n, ng, nc, t, b, white, white, white, roughness, metallic, 1.0, 0.0, wp.vec3(0.0),
        ior1, ior2, transmission, 0.0, white, clearcoat, roughness, thin, xi0, xi1, xi2,
    )  # fmt: skip
    event[i] = s.event_type
    sampled_pdf[i] = s.pdf
    if s.event_type == pwk.BSDF_EVENT_ABSORB:
        return
    e = pwk._bsdf_evaluate(
        to_eye, s.direction, n, ng, nc, t, b, white, white, white, roughness, metallic, 1.0, 0.0, wp.vec3(0.0),
        ior1, ior2, transmission, 0.0, white, clearcoat, roughness, thin, xi2,
    )  # fmt: skip
    evaluated_pdf[i] = e.pdf
    # bsdf_over_pdf * pdf must equal the evaluated BSDF value (first channel; inputs are white).
    value = e.bsdf_diffuse[0] + e.bsdf_glossy[0]
    ratio[i] = wp.vec2(s.bsdf_over_pdf[0] * s.pdf, value)


def _normalize(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


CASES = {
    # Inside solid glass below the critical angle: rough microfacets refract or totally reflect.
    "solid_glass_inside": dict(to_eye=(0.55, 0.05, 0.83), roughness=0.6, ior1=1.5, ior2=1.0, transmission=1.0),
    "solid_glass_outside": dict(to_eye=(0.3, 0.2, 0.9), roughness=0.3, ior1=1.0, ior2=1.5, transmission=1.0),
    "rough_thin_sheet": dict(to_eye=(0.0, 0.0, 1.0), roughness=0.5, ior1=1.0, ior2=1.5, transmission=1.0, thin=1),
    "rough_thin_sheet_grazing": dict(to_eye=(0.9, 0.0, 0.3), roughness=0.5, ior1=1.0, ior2=1.5, transmission=1.0, thin=1),
    # A normal-mapped sheet: transmitted directions can lie below Ng but above the shading normal.
    "rough_thin_sheet_tilted": dict(to_eye=(0.3, 0.1, 0.95), roughness=0.7, ior1=1.0, ior2=1.5, transmission=1.0, thin=1, tilt=0.33),
    "metal": dict(to_eye=(0.5, 0.3, 0.8), roughness=0.4, metallic=1.0),
    "tilted_clearcoat": dict(to_eye=(0.2, 0.1, 0.95), roughness=0.2, clearcoat=1.0, nc=(np.sin(0.35), 0.0, np.cos(0.35))),
}  # fmt: skip


@pytest.mark.gpu
@pytest.mark.parametrize("case", sorted(CASES))
def test_sampled_and_evaluated_bsdf_agree(case):
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    c = {
        "metallic": 0.0,
        "ior1": 1.0,
        "ior2": 1.5,
        "transmission": 0.0,
        "clearcoat": 0.0,
        "thin": 0,
        "nc": (0, 0, 1),
        "tilt": 0.0,
    }
    c.update(CASES[case])
    outputs = [wp.zeros(COUNT, dtype=float), wp.zeros(COUNT, dtype=float), wp.zeros(COUNT, dtype=wp.vec2)]
    events = wp.zeros(COUNT, dtype=int)
    wp.launch(
        _sample_then_evaluate,
        dim=COUNT,
        inputs=[
            wp.vec3(*_normalize(c["to_eye"])),
            c["tilt"],
            wp.vec3(*_normalize(c["nc"])),
            c["roughness"],
            c["metallic"],
            c["ior1"],
            c["ior2"],
            c["transmission"],
            c["clearcoat"],
            c["thin"],
            7,
            *outputs,
            events,
        ],
    )
    sampled, evaluated, values = (a.numpy() for a in outputs)
    valid = events.numpy() != pwk.BSDF_EVENT_ABSORB
    assert valid.sum() > COUNT // 4
    # Ignore densities so large that float rounding dominates (near-delta configurations).
    finite = valid & (sampled < 1.0e4)
    np.testing.assert_allclose(evaluated[finite], sampled[finite], rtol=2.0e-2, atol=1.0e-4)
    np.testing.assert_allclose(values[finite, 1], values[finite, 0], rtol=2.0e-2, atol=1.0e-4)
