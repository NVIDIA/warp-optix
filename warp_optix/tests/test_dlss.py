# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DLSS Ray Reconstruction through the driver's built-in runtime (NGX header-only)."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp
from warp_optix._src.pathtracing import denoising as denoising_module
from warp_optix._src.pathtracing import pathtracing_viewer as viewer_module
from warp_optix.pathtracing import (
    DenoiserInputs,
    DlssDenoiser,
    PathTracer,
    Renderer,
    dlss_rr_available,
    dlss_rr_requirements,
)

from warp_optix import native

DLSS_BUILT = bool(getattr(native, "DLSS_ENABLED", False))


def _dlss_runs() -> bool:
    return DLSS_BUILT and wp.is_cuda_available() and dlss_rr_available("cuda:0")


requires_dlss = pytest.mark.skipif(
    not _dlss_runs(), reason="needs a DLSS build and a driver with the built-in runtime (R620+)"
)
VIEW = np.eye(4, dtype=np.float32)
PROJECTION = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -1], [0, 0, -0.1, 0]], np.float32)


def _noisy_inputs(width, height, seed=0):
    rng = np.random.default_rng(seed)
    color = np.full((height, width, 4), 0.5, np.float32)
    color[..., :3] *= rng.uniform(0.0, 2.0, (height, width, 3)).astype(np.float32)
    normal = np.zeros((height, width, 4), np.float32)
    normal[..., 2] = 1.0
    normal[..., 3] = 0.5  # roughness
    return DenoiserInputs(
        color=wp.array(color, dtype=wp.vec4, device="cuda:0"),
        normal=wp.array(normal, dtype=wp.vec4, device="cuda:0"),
        albedo=wp.full((height, width), wp.vec4(0.8), dtype=wp.vec4, device="cuda:0"),
        motion=wp.zeros((height, width), dtype=wp.vec2, device="cuda:0"),
        depth=wp.full((height, width), 5.0, dtype=float, device="cuda:0"),
        specular_albedo=wp.full((height, width), wp.vec4(0.04), dtype=wp.vec4, device="cuda:0"),
    )


def test_package_ships_no_dlss_binary():
    # The Ray Reconstruction runtime comes from the driver; nothing NGX is installed.
    package_dir = Path(native.__file__).resolve().parent if hasattr(native, "__file__") else None
    for root in filter(None, (package_dir, Path(denoising_module.__file__).resolve().parents[1])):
        assert not list(root.glob("*nvngx*")) and not list(root.glob("*dlss*.dll"))


def test_build_flag_matches_bindings():
    # The DLSS SDK portions are confined to warp_optix._dlss, which ships with
    # the NVIDIA RTX SDKs License beside it; _ext holds none of them.
    from warp_optix import _ext

    assert not any("dlss" in name.lower() or "ngx" in name.lower() for name in dir(_ext))
    assert DLSS_BUILT == hasattr(native, "DlssRRContext")
    if DLSS_BUILT:
        from warp_optix import _dlss

        assert native.DLSS_SDK_VERSION > 0
        license_file = Path(_dlss.__file__).resolve().parent / "licenses" / "NVIDIA_RTX_SDKs_LICENSE.txt"
        assert license_file.read_text(encoding="utf-8").startswith("NVIDIA RTX SDKs LICENSE")


def test_requirements_report_missing_build(monkeypatch):
    monkeypatch.setattr(native, "DLSS_ENABLED", False, raising=False)
    info = dlss_rr_requirements("cuda:0")
    assert info["supported"] is False and "WARP_OPTIX_ENABLE_DLSS" in info["reason"]
    assert dlss_rr_available("cuda:0") is False
    with pytest.raises(RuntimeError, match="built without DLSS"):
        DlssDenoiser(64, 64)


def test_requirements_reject_cpu():
    if not DLSS_BUILT:
        pytest.skip("requires a DLSS build")
    info = dlss_rr_requirements("cpu")
    assert info["supported"] is False and "CUDA" in info["reason"]


@pytest.mark.skipif(not (DLSS_BUILT and wp.is_cuda_available()), reason="requires a DLSS build and CUDA")
def test_requirements_query_returns_diagnostics():
    # Works on any driver: older ones report unsupported with a reason instead of raising.
    info = dlss_rr_requirements("cuda:0")
    assert {"supported", "result", "result_string", "feature_supported"} <= set(info)
    if not info["supported"]:
        assert "R620" in info["reason"]


def test_quality_and_size_validation(monkeypatch):
    with pytest.raises(ValueError, match="quality"):
        denoising_module._dlss_quality("ultra")
    if not DLSS_BUILT:
        return
    with pytest.raises(ValueError, match="positive"):
        DlssDenoiser(0, 32)
    with pytest.raises(ValueError, match="at least the render size"):
        DlssDenoiser(64, 64, output_size=(32, 32))


def test_renderer_accepts_dlss_mode_and_validates_quality():
    assert Renderer._normalize_denoiser("DLSS") == "dlss"
    with pytest.raises(ValueError, match="dlss"):
        Renderer._normalize_denoiser("ngx")
    with pytest.raises(ValueError, match="dlss_quality"):
        Renderer(width=8, height=8, dlss_quality="best")


class _FakeStream:
    device = "cuda:0"


def test_renderer_auto_never_selects_dlss(monkeypatch):
    # DLSS is used only when selected explicitly: 'auto' must
    # not even query it, and an explicit request on an unsupported system fails.
    queries = []

    def requirements(device):
        queries.append(device)
        return {"supported": False, "reason": "too old"}

    monkeypatch.setattr(viewer_module, "dlss_rr_requirements", requirements)
    created = []
    monkeypatch.setattr(viewer_module, "OptixDenoiser", lambda *args, **kwargs: created.append(kwargs) or object())
    renderer = Renderer.__new__(Renderer)
    renderer._render_stream = _FakeStream()
    renderer.width, renderer.height = 64, 48
    renderer.dlss_quality = "dlaa"
    renderer.optix_upscale = False
    renderer.denoiser = "auto"
    renderer._device = object()
    renderer._optix_denoiser = None
    renderer._dlss_denoiser = None
    renderer._converging = False
    renderer._converge_denoiser = None
    renderer._converge_dlss = None
    renderer._sync_prev_camera_matrices_to_current = lambda: None
    sizes = []

    def set_render_resolution(w, h):
        sizes.append((w, h))
        renderer._render_width, renderer._render_height = w, h

    renderer._set_render_resolution = set_render_resolution
    renderer._init_denoiser()
    assert queries == [] and renderer.active_denoiser == "optix" and len(created) == 1
    renderer.denoiser = "dlss"
    with pytest.raises(RuntimeError, match="too old"):
        renderer._init_dlss_denoiser()


@requires_dlss
@pytest.mark.gpu
def test_renderer_resizes_with_dlss_and_recovers_from_rejected_size(monkeypatch):
    tracer = PathTracer(width=256, height=192, denoiser="dlss", enable_set=False)
    try:
        tracer.initialize()
        tracer.scene.create_cornell_box()
        tracer.build_scene()
        for width, height in ((1287, 723), (320, 240)):
            tracer.resize(width, height)
            assert tracer.active_denoiser == "dlss"
            assert tracer.denoiser_error is None
            assert tracer.render_resolution == DlssDenoiser.optimal_render_size((width, height))
            tracer.render_frame()
            assert tracer.get_frame().shape == (height, width, 4)

        def reject_size(**kwargs):
            raise RuntimeError("InvalidParameter")

        with monkeypatch.context() as patch:
            # The minimum window size can vary with the driver.
            patch.setattr(viewer_module, "DlssDenoiser", reject_size)
            tracer.resize(16, 64)
        assert tracer.denoiser == "dlss"
        assert tracer.active_denoiser == "none"
        assert "InvalidParameter" in tracer.denoiser_error
        assert tracer.render_resolution == (16, 64)
        tracer.render_frame()
        assert tracer.get_frame().shape == (64, 16, 4)

        tracer.resize(256, 192)
        assert tracer.active_denoiser == "dlss"
        assert tracer.denoiser_error is None
        tracer.render_frame()
        assert tracer.get_frame().shape == (192, 256, 4)
    finally:
        tracer.close()
    assert dlss_rr_available("cuda:0")


@requires_dlss
@pytest.mark.gpu
@pytest.mark.parametrize("quality", ["dlaa", "balanced"])
def test_denoises_and_upscales_with_driver_runtime(quality):
    output_size = (256, 192)
    width, height = DlssDenoiser.optimal_render_size(output_size, quality)
    if quality == "dlaa":
        assert (width, height) == output_size
    else:
        assert width < output_size[0] and height < output_size[1]
    denoiser = DlssDenoiser(width, height, output_size=output_size, quality=quality, device="cuda:0")
    try:
        for frame in range(6):
            output = denoiser.apply(
                _noisy_inputs(width, height, seed=frame),
                view_matrix=VIEW,
                projection_matrix=PROJECTION,
                reset=frame == 0,
            ).numpy()
    finally:
        denoiser.close()
    rgb = output[..., :3]
    assert output.shape == (output_size[1], output_size[0], 4)
    assert np.isfinite(output).all()
    # Uniform noise around 0.5 (std ~0.29) reconstructs to a flat 0.5.
    assert abs(rgb.mean() - 0.5) < 0.02 and rgb.std() < 0.05


@requires_dlss
@pytest.mark.gpu
def test_denoiser_requires_every_guide_and_rejects_use_after_close():
    denoiser = DlssDenoiser(64, 48, device="cuda:0")
    inputs = _noisy_inputs(64, 48)
    missing = DenoiserInputs(inputs.color, inputs.normal, inputs.albedo, inputs.motion)
    with pytest.raises(ValueError, match="depth"):
        denoiser.apply(missing, view_matrix=VIEW, projection_matrix=PROJECTION)
    wrong = _noisy_inputs(32, 48)
    with pytest.raises(ValueError, match="shape"):
        denoiser.apply(wrong, view_matrix=VIEW, projection_matrix=PROJECTION)
    with pytest.raises(ValueError, match="4x4"):
        denoiser.apply(inputs, view_matrix=np.eye(3), projection_matrix=PROJECTION)
    denoiser.close()
    denoiser.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        denoiser.apply(inputs, view_matrix=VIEW, projection_matrix=PROJECTION)


@requires_dlss
def test_restir_gi_dlss_reprojection_and_resize():
    api = PathTracer(640, 360, denoiser="dlss", restir_gi=True, enable_set=False)
    try:
        api.initialize()
        api.add_box((-3, -2, -1), (3, 2, 0), api.create_diffuse_material((0.8, 0.5, 0.2)))
        api.set_camera_look_at((0, 0, 3), (0, 0, 0))
        api.build_scene()
        api.set_environment_color((1, 1, 1))
        for width, quality in ((640, "balanced"), (768, "dlaa")):
            api.resize(width, 360)
            api.set_denoiser("dlss", dlss_quality=quality)
            for step in range(4):
                api.set_camera_look_at((0.05 * step, 0, 3), (0, 0, 0))
                api.render_frame()
                assert api.active_denoiser == "dlss"
                assert api._viewer._launch_params.gi_history == (step > 0)
                frame = api.get_frame()
                assert frame.shape[:2] == (360, width)
                assert np.isfinite(frame).all() and frame[..., :3].mean() > 0.05
            assert (api.render_resolution[0] < width) == (quality == "balanced")
            assert api._viewer._gi[0].shape == api.render_resolution[::-1]
    finally:
        api.close()
