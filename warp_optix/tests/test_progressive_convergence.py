# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import warp as wp
from warp_optix.pathtracing import PathTracer

pytestmark = [pytest.mark.gpu, pytest.mark.render]


def _new_api(**kwargs):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    api = PathTracer(width=64, height=48, enable_set=False, backface_culling=False, **kwargs)
    api.initialize()
    floor = api.create_diffuse_material((0.7, 0.7, 0.7))
    ball = api.create_diffuse_material((0.8, 0.2, 0.1))
    api.add_box((-3.0, -0.2, -3.0), (3.0, 0.0, 3.0), floor)
    api.add_sphere((0.0, 0.6, 0.0), 0.6, 24, ball)
    api.set_camera_look_at((0.0, 1.2, 3.0), (0.0, 0.5, 0.0))
    api.build_scene()
    api.set_environment_color((1.0, 1.0, 1.0))
    return api


def _fake_clock(api):
    now = [0.0]
    api.viewer._clock = lambda: now[0]
    return now


@pytest.mark.parametrize(
    "denoiser",
    [
        {"denoiser": "optix", "optix_upscale": True},
        {"denoiser": "dlss"},
        {"denoiser": "dlss", "converge_denoiser": "optix"},
    ],
    ids=["optix_2x", "dlss", "dlss_then_optix"],
)
def test_still_camera_converges_at_full_resolution_and_motion_resumes_interactive_rendering(denoiser):
    if denoiser["denoiser"] == "dlss":
        from warp_optix._src.pathtracing.denoising import dlss_rr_available  # noqa: PLC0415

        if not wp.is_cuda_available() or not dlss_rr_available():
            pytest.skip("DLSS Ray Reconstruction unavailable")
    try:
        api = _new_api(restir_gi=True, converge_after=0.5, converge_max_samples=6, **denoiser)
    except RuntimeError as exc:
        pytest.skip(f"{denoiser['denoiser']} unavailable: {exc}")
    try:
        now = _fake_clock(api)
        api.render_frame()
        interactive = api.render_resolution
        assert interactive[0] < 64
        now[0] = 0.4
        api.render_frame()
        assert not api.converging

        interactive_frame = api.get_frame()
        now[0] = 0.6
        api.render_frame()
        assert api.converging
        assert api.render_resolution == (64, 48)
        uses_dlss = denoiser["denoiser"] == "dlss" and denoiser.get("converge_denoiser", "auto") == "auto"
        assert api.viewer._converge_dlss_active == uses_dlss
        # The display keeps the interactive frame until the denoised accumulation is better.
        np.testing.assert_array_equal(api.get_frame(), interactive_frame)
        assert api.viewer._gi[0].shape[0] == 0  # Converged images use unbiased path tracing.
        for _ in range(10):
            api.render_frame()
        assert api.converged_samples == 6
        frame = api.get_frame()
        assert frame.shape[:2] == (48, 64)
        assert np.all(np.isfinite(frame)) and frame.mean() > 0.05

        api.set_camera_look_at((0.1, 1.2, 3.0), (0.0, 0.5, 0.0))
        api.render_frame()
        assert not api.converging
        assert api.render_resolution == interactive
        assert api.viewer._gi[0].shape == interactive[::-1]

        now[0] = 1.2
        api.render_frame()
        assert api.converging
        api.reset_convergence()
        api.render_frame()
        assert not api.converging
        # Restarting convergence every frame, as animated scenes do, keeps the interactive history.
        api.viewer._denoiser_reset_history = False
        api.reset_convergence()
        assert not api.viewer._denoiser_reset_history
    finally:
        api.close()


def test_converged_image_matches_plain_path_tracing():
    """ReSTIR GI is off while converging, so the average matches ordinary multi-sample rendering."""
    api = _new_api(denoiser="none", restir_gi=True, converge_after=0.0, samples_per_frame=64)
    reference = _new_api(denoiser="none", samples_per_frame=512)
    try:
        api.render_frame()  # The first frame starts the still-camera timer.
        for _ in range(8):
            api.render_frame()
        assert api.converged_samples == 512
        reference.render_frame()
        converged = api.viewer._converge_output.numpy()[..., :3]
        expected = reference.viewer._accum_buffer.numpy()[..., :3]
        assert np.all(np.isfinite(converged))
        assert abs(converged.mean() / expected.mean() - 1.0) < 0.02
        assert np.sqrt(np.mean((converged - expected) ** 2)) < 0.1 * expected.mean()

        api.set_denoiser("auto")  # Leaving convergence through a same-size reinitialization.
        assert not api.converging
        assert api.viewer._gi[0].shape == (48, 64)
    finally:
        api.close()
        reference.close()


def test_runtime_changes_while_converging():
    """Lowering the sample limit before the reveal keeps the held frame; a sky change restarts convergence."""
    try:
        api = _new_api(denoiser="optix", converge_after=0.0)
    except RuntimeError as exc:
        pytest.skip(f"OptiX denoiser unavailable: {exc}")
    try:
        _fake_clock(api)
        api.render_frame()
        api.render_frame()
        assert api.converging and api.converged_samples < 32
        api.viewer.converge_max_samples = 1
        api.render_frame()
        wp.synchronize()
        assert np.all(np.isfinite(api.get_frame()))

        assert api.converging
        api.set_sun_direction(0.3, 1.0, 0.2)
        api.render_frame()
        assert not api.converging
    finally:
        api.close()
