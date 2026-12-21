# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import warp as wp
from warp_optix._src.pathtracing.environment_map import EnvironmentMap
from warp_optix.pathtracing import PathTracer

pytestmark = [pytest.mark.gpu, pytest.mark.render]


def _new_gpu_api(width=64, height=48, *, max_bounces=4):
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")

    api = PathTracer(
        width=width,
        max_bounces=max_bounces,
        height=height,
        denoiser="none",
        enable_set=False,
        backface_culling=False,
    )
    api.initialize()
    return api


def _render_glass_sheet(reverse_winding):
    api = _new_gpu_api()
    try:
        glass = api.scene.materials.add_glass(
            ior=1.45,
            tint=(0.58, 0.74, 1.0),
            transmission=0.97,
        )
        backdrop = api.create_emissive_material((0.8, 0.3, 0.05), intensity=3.0)
        quad = np.asarray(
            ((-1.4, -1.0, 0.0), (1.4, -1.0, 0.0), (1.4, 1.0, 0.0), (-1.4, 1.0, 0.0)),
            dtype=np.float32,
        )
        glass_indices = np.asarray(
            ((0, 2, 1), (0, 3, 2)) if reverse_winding else ((0, 1, 2), (0, 2, 3)),
            dtype=np.uint32,
        )
        backdrop_indices = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.uint32)
        glass_geometry = api.create_mesh(
            quad + np.asarray((0.0, 0.0, 0.5), dtype=np.float32),
            glass_indices,
            material_id=glass,
        )
        backdrop_geometry = api.create_mesh(
            quad,
            backdrop_indices,
            material_id=backdrop,
        )
        api.create_instance(glass_geometry)
        api.create_instance(backdrop_geometry)
        api.set_camera_look_at((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
        api.build_scene()
        api.set_environment_color((0.02, 0.04, 0.08))

        frames = []
        for _ in range(4):
            api.render_frame()
            frames.append(api.get_frame()[..., :3].copy())
        return float(np.mean(frames))
    finally:
        api.close()


def test_two_sided_physical_glass_transmits_for_both_windings():
    """Catch double face orientation in the real thin-glass render path."""
    front_luminance = _render_glass_sheet(reverse_winding=False)
    back_luminance = _render_glass_sheet(reverse_winding=True)

    assert front_luminance > 0.2
    assert back_luminance > 0.2
    assert back_luminance / front_luminance == pytest.approx(1.0, rel=0.15)


def test_instance_updates_refit_rebuild_tlas_and_produce_motion_vectors():
    """Host instance updates refit the TLAS, periodically rebuild it, and drive motion vectors."""
    api = _new_gpu_api(width=96, height=64)
    try:
        material = api.create_emissive_material((1.0, 0.3, 0.05), intensity=2.0)
        quad = np.asarray(((-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)), dtype=np.float32)
        geometry = api.create_mesh(quad, np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.uint32), material_id=material)
        instance = api.create_instance_with_transform(geometry, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        api.set_camera_look_at((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
        api.build_scene()
        scene = api.scene

        for _ in range(scene._max_tlas_updates):
            api.rebuild_tlas()
        assert scene._tlas_updates_since_build == scene._max_tlas_updates
        api.rebuild_tlas()
        assert scene._tlas_updates_since_build == 0

        api.render_frame()
        api.render_frame()
        assert float(np.max(np.abs(api._viewer._motion_buffer.numpy()))) < 5.0e-5
        api.set_instance_transform(instance, (0.25, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        api.rebuild_tlas()
        api.render_frame()
        magnitude = np.linalg.norm(api._viewer._motion_buffer.numpy(), axis=-1)
        assert float(np.max(magnitude)) > 1.0
        assert int(np.count_nonzero(magnitude > 1.0e-5)) > 100

        # Runtime instance additions must not upload into the old motion buffers.
        for count in (2, 3):
            api.create_instance(geometry)
            api.build_scene()
            api.render_frame()
            assert scene._device_instance_transforms.shape == (count, 12)
            assert api._viewer._prev_instance_transforms_buffer.shape == (count, 12)
            assert np.isfinite(api.get_frame()).all()
    finally:
        api.close()


def test_double_sided_instance_is_hit_from_behind_after_refit():
    """Toggling culling preserves the device transform and refits the live TLAS."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    api = PathTracer(width=32, height=32, denoiser="none", enable_set=False, backface_culling=True)
    api.initialize()
    try:
        material = api.create_emissive_material((1.0, 0.3, 0.05), intensity=2.0)
        quad = np.asarray(((-0.3, -0.3, 0.0), (0.3, -0.3, 0.0), (0.3, 0.3, 0.0), (-0.3, 0.3, 0.0)), dtype=np.float32)
        # Clockwise winding seen from the camera, so the camera sees the back face.
        geometry = api.create_mesh(quad, np.asarray(((0, 2, 1), (0, 3, 2)), dtype=np.uint32), material_id=material)
        instance = api.create_instance(geometry)
        api.set_instance_material(instance, material)
        api.set_camera_look_at((5.0, 0.0, 2.0), (5.0, 0.0, 0.0))
        api.build_scene()
        scene = api.scene
        assert api.set_instance_transform_arrays(
            wp.array([instance], dtype=wp.int32, device=scene.device),
            wp.array([(5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)], dtype=wp.transform, device=scene.device),
            wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=scene.device),
            np.eye(4, dtype=np.float32),
        )
        api.rebuild_tlas()
        tlas = scene._ias
        flags = scene._instance_flags.numpy().copy()
        api.set_use_procedural_sky(False)
        api.set_environment_color((0.2, 0.2, 0.2))
        assert api.render_stream is api.viewer.render_stream

        def center_and_background():
            api.render_frame()
            frame = api.get_frame()[..., :3]
            return frame[16, 16].copy(), frame[0, 0].copy()

        culled, background = center_and_background()
        api.set_instance_double_sided(instance, True)
        api.rebuild_tlas()
        double_sided, _ = center_and_background()

        assert scene._device_instance_transforms.numpy()[instance, 3] == 5.0
        assert scene._ias is tlas
        np.testing.assert_allclose(culled, background, atol=0.02)
        assert np.max(np.abs(double_sided - background)) > 0.1

        api.set_instance_double_sided(instance, False)
        api.rebuild_tlas()
        np.testing.assert_array_equal(scene._instance_flags.numpy(), flags)
    finally:
        api.close()


def test_restir_gi_reduces_variance_and_preserves_guides():
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")

    def render(enabled):
        # Isolate history reuse from the different roulette probabilities on diffuse paths.
        api = PathTracer(160, 96, denoiser="none", restir_gi=enabled, enable_set=False, russian_roulette_start_bounce=5)
        try:
            api.initialize()
            wall = api.create_diffuse_material((0.7, 0.6, 0.5))
            api.add_box((-5, -3, -1), (5, 3, 0), wall)
            api.add_box((-5, -3, 0), (-1, 3, 4), wall)
            api.add_sphere((0.6, 0, 0.4), 0.4, 16, api.create_metallic_material((0.8, 0.7, 0.6)))
            api.set_camera_look_at((0, 0, 3), (0, 0, 0))
            api.build_scene()
            api.set_environment_color((1, 1, 1))
            viewer = api._viewer
            frames = []
            for i in range(18):
                if i == 17:
                    api.reset_temporal_history()
                api.render_frame()
                wp.synchronize_stream(api.render_stream)
                frames.append(viewer._color_buffer.numpy()[..., :3].copy())
                if i == 8:
                    guides = [
                        getattr(viewer, f"_{name}_buffer").numpy().copy()
                        for name in ("motion", "depth", "normal_roughness", "diffuse", "specular", "spec_hit_dist")
                    ]
            return np.stack(frames), guides
        finally:
            api.close()

    baseline, expected = render(False)
    reused, actual = render(True)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(reused[[0, -1]], baseline[[0, -1]], atol=2e-5)
    assert reused.mean() == pytest.approx(baseline.mean(), rel=0.03)
    assert reused[1:-1].var(axis=0).mean() < 0.9 * baseline[1:-1].var(axis=0).mean()


def test_last_bounce_includes_bsdf_sampled_sky():
    """A Lambertian plane under uniform sky has the same radiance at every depth."""
    api = _new_gpu_api(width=128, height=96)
    try:
        color = (0.8, 0.6, 0.4)
        material = api.create_pbr_material(color, roughness=1.0, metallic=0.0, specular=0.0, base_color_scale=1.0)
        api.add_box((-5, -5, -1), (5, 5, 0), material)
        api.set_camera_look_at((0, 0, 3), (0, 0, 0))
        api.build_scene()
        api.set_environment_color((1, 1, 1))
        for depth in (1, 4):
            api.set_ray_budget(max_bounces=depth)
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            rgb = api._viewer._color_buffer.numpy()[..., :3]
            np.testing.assert_allclose(rgb.mean(axis=(0, 1)), color, rtol=0.03)
    finally:
        api.close()


def test_long_diffuse_paths_preserve_energy_with_roulette():
    """Compare stochastic termination against tracing every bounce in a diffuse enclosure."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    api = PathTracer(128, 80, denoiser="none", restir_gi=True, enable_set=False, max_bounces=10)
    try:
        api.initialize()
        wall = api.create_diffuse_material((0.75, 0.75, 0.75))
        api.add_box((-3, -2, -1), (3, 2, 0), wall)
        api.add_box((-3, -2, 4), (3, 2, 5), wall)
        api.add_box((-3, -3, 0), (3, -2, 4), wall)
        api.add_box((-4, -2, 0), (-3, 2, 4), wall)
        api.add_box((3, -2, 0), (4, 2, 4), wall)
        api.set_camera_look_at((0, 0, 3), (0, 0, 0))
        api.build_scene()
        api.set_environment_color((1, 1, 1))

        def energy(start):
            api.set_ray_budget(russian_roulette_start_bounce=start, samples_per_frame=16)
            api.reset_temporal_history()
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            return api._viewer._accum_buffer.numpy()[..., :3].mean()

        reference = energy(11)
        assert reference > 0.05
        assert energy(3) == pytest.approx(reference, rel=0.03)
    finally:
        api.close()


def test_window_transmission_and_absorption():
    """Observe a diffuse wall lit from behind the camera through a window."""

    def render(pane, depth=8):
        api = PathTracer(96, 64, denoiser="none", enable_set=False, max_bounces=depth, samples_per_frame=16)
        try:
            api.initialize()
            wall = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
            api.add_box((-20, -20, -1), (20, 20, 0), wall)
            if pane == "thin":
                glass = api.scene.materials.add_glass(tint=(0.25, 0.5, 1.0))
                vertices = np.array([(-100, -100, 4), (-100, 100, 4), (100, 100, 4), (100, -100, 4)], dtype=np.float32)
                api.create_instance(
                    api.create_mesh(vertices, np.array([(0, 1, 2), (0, 2, 3)], dtype=np.uint32), material_id=glass)
                )
            elif pane == "solid":
                glass = api.scene.materials.add_gltf_material(
                    metallic=0.0,
                    roughness=0.0,
                    transmission=1.0,
                    ior=1.5,
                    thickness=1.0,
                    attenuation_color=(0.25, 0.5, 1.0),
                    attenuation_distance=1.0,
                )
                api.add_box((-100, -100, 4), (100, 100, 5), glass)
            api.set_camera_look_at((0, 0, 3), (0, 0, 0))
            api.build_scene()
            api.set_environment_color((1, 1, 1))
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            return api._viewer._accum_buffer.numpy()[..., :3].mean(axis=(0, 1))
        finally:
            api.close()

    sky = render("open")
    thin = render("thin") / sky
    solid = render("solid") / sky
    # At one bounce both MIS techniques see the same straight path through
    # the sheet. There is no contribution from internal room reflections.
    terminal = render("thin", depth=1) / sky
    assert 0.88 < terminal[2] < 0.95
    np.testing.assert_allclose(terminal[:2] / terminal[2], (0.25, 0.5), atol=0.01)
    # The blue channel is clear. Neither window should add illumination.
    for transmission in (thin, solid):
        assert 0.88 < transmission[2] < 1.02
        assert 0.15 < transmission[0] < 0.32
        assert 0.37 < transmission[1] < 0.57
    # Oblique rays travel farther than the normal-incidence attenuation distance.
    assert solid[0] < thin[0]


def test_direct_light_samples_preserve_energy_and_reduce_noise():
    api = _new_gpu_api(width=128, height=96)
    try:
        wall = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
        api.add_box((-5, -5, -1), (5, 5, 0), wall)
        api.scene.add_light_sphere((0, 1, 2), 0.3, (1, 1, 1), 8)
        api.scene.add_light_sphere((2, 0, 1), 0.1, (1, 1, 1), 1)
        api.set_camera_look_at((0, 0, 3), (0, 0, 0))
        api.build_scene()
        api.set_environment_color((0, 0, 0))

        def sample(count):
            api.set_ray_budget(direct_light_samples=count)
            frames = []
            for _ in range(8):
                api.render_frame()
                wp.synchronize_stream(api.render_stream)
                frames.append(api._viewer._color_buffer.numpy()[..., 0].copy())
            return np.stack(frames)

        one = sample(1)
        first_pipeline = api.viewer._pipeline
        four = sample(4)
        assert api.viewer._pipeline is not first_pipeline
        # Replay the same random sequence after switching back to the cached pipeline.
        api.viewer.sample_index = 0
        np.testing.assert_array_equal(sample(1), one)
        assert api.viewer._pipeline is first_pipeline
        assert four.mean() == pytest.approx(one.mean(), rel=0.03)
        assert four.var(axis=0).mean() < 0.4 * one.var(axis=0).mean()
    finally:
        api.close()


def test_emissive_mirror_counts_emission_once():
    api = _new_gpu_api()
    try:
        emission = (1.0, 0.5, 0.25)
        mirror = api.create_pbr_material((1.0, 1.0, 1.0), roughness=0.0, metallic=1.0, emissive=emission)
        api.add_box((-10, -10, -1), (10, 10, 0), mirror)
        absorber = api.create_pbr_material((0.0, 0.0, 0.0), roughness=1.0, metallic=0.0, specular=0.0)
        api.add_box((-10, -10, 4), (10, 10, 5), absorber)
        api.set_camera_look_at((0, 0, 3), (0, 0, 0))
        api.build_scene()
        api.set_environment_color((0, 0, 0))
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        rgb = api._viewer._color_buffer.numpy()[..., :3]
        np.testing.assert_allclose(rgb.mean(axis=(0, 1)), emission, rtol=0.01)
    finally:
        api.close()


def test_environment_sampling_matches_filtered_radiance_and_resets_history():
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    api = PathTracer(128, 80, denoiser="none", enable_set=False, restir_gi=True, samples_per_frame=8)
    try:
        api.initialize()
        floor = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
        api.add_box((-20, -1, -20), (20, 0, 20), floor)
        api.set_camera_look_at((0, 3, 0), (0, 0, 0), up=(0, 0, 1))
        api.build_scene()

        def measure(count):
            api.set_ray_budget(direct_light_samples=count)
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            return api._viewer._accum_buffer.numpy()[..., :3].mean()

        api.set_environment_color((1.0, 1.0, 1.0))
        assert measure(16) == pytest.approx(0.8, rel=0.01)
        # A bright north row and a black south row give L(theta)=2 up to
        # pi/4, then 3-4*theta/pi to the horizon under bilinear filtering.
        # Integrate L(theta)*sin(2*theta) over the upper hemisphere.
        env = EnvironmentMap()
        pixels = np.zeros((2, 4, 3), dtype=np.float32)
        pixels[0] = 2.0
        assert env.load_from_array(pixels)
        api._viewer._replace_environment(env)
        for count in (1, 16):
            assert measure(count) == pytest.approx(0.8 * (1.5 + 1 / np.pi), rel=0.01)

        api.set_environment_color((0.0, 0.0, 0.0))
        api.set_ray_budget(samples_per_frame=1)
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        assert not api._viewer._color_buffer.numpy()[..., :3].any()
    finally:
        api.close()


def test_terminal_ray_collects_mesh_emission():
    api = _new_gpu_api(width=128, height=96)
    try:
        wall = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
        emitter = api.create_emissive_material((1.0, 1.0, 1.0), intensity=1.0)
        api.add_box((-20, -20, -1), (20, 20, 0), wall)
        api.add_box((-100, -100, 4), (100, 100, 5), emitter)
        api.set_camera_look_at((0, 0, 3), (0, 0, 0))
        api.build_scene()
        api.set_environment_color((0.0, 0.0, 0.0))
        api.set_ray_budget(max_bounces=1)
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        assert api._viewer._color_buffer.numpy()[..., :3].mean() == pytest.approx(0.8, rel=0.01)
    finally:
        api.close()


def test_oblique_ray_through_parallel_glass():
    """Place an emitter edge where the central ray should land after two refractions."""
    api = _new_gpu_api(width=128, height=64)
    try:
        api.set_backface_culling(True)
        glass = api.scene.materials.add_gltf_material(
            metallic=0.0, roughness=0.0, transmission=1.0, ior=1.5, thickness=1.0
        )
        api.add_box((-10, -10, 1), (10, 10, 2), glass)
        # At 45 degrees the ray crosses two units of air and one of glass in Z.
        edge = 2.0 + np.tan(np.arcsin(np.sin(np.pi / 4) / 1.5))
        vertices = np.array([(edge, -10, 0), (10, -10, 0), (10, 10, 0), (edge, 10, 0)], dtype=np.float32)
        emitter = api.create_emissive_material((1, 1, 1))
        api.create_instance(
            api.create_mesh(vertices, np.array([(0, 1, 2), (0, 2, 3)], dtype=np.uint32), material_id=emitter)
        )
        api.set_camera_look_at((0, 0, 3), (1, 0, 2), fov=8.0)
        api.build_scene()
        api.set_environment_color((0, 0, 0))
        api.set_ray_budget(samples_per_frame=8)
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        profile = api._viewer._accum_buffer.numpy()[..., 0].mean(axis=0)
        assert abs(int(np.argmax(profile > 0.5)) - 64) <= 1
    finally:
        api.close()


@pytest.mark.parametrize("sky, expected", [(0.0, 0.2), (1.0, 0.8)])
def test_nearest_sphere_blocks_lights_and_environment(sky, expected):
    """A unit-radiance sphere fills a cone with sin(theta) = 1/2 at the receiver."""
    api = _new_gpu_api()
    try:
        wall = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
        api.add_box((-2, -2, -1), (2, 2, 0), wall)
        api.set_camera_look_at((0, 0, 1), (0, 0, 0), fov=1)
        api.scene.add_light_sphere((0, 0, 3), 1.5, (1, 1, 1), 1)
        api.scene.add_light_sphere((0, 0, 6), 1, (1, 1, 1), 100)
        api.build_scene()
        api.set_environment_color((sky,) * 3)
        for count in (1, 8):
            api.set_ray_budget(direct_light_samples=count, samples_per_frame=32)
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            rgb = api._viewer._accum_buffer.numpy()[..., :3]
            assert rgb.mean() == pytest.approx(expected, rel=0.02)
    finally:
        api.close()


def test_restir_reset_removes_previous_camera_with_multiple_samples():
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")

    def render(start_x):
        api = PathTracer(96, 64, denoiser="none", enable_set=False, restir_gi=True, samples_per_frame=4)
        try:
            api.initialize()
            api.add_box((-5, -5, -1), (5, 5, 0), api.create_diffuse_material((0.8,) * 3))
            api.set_camera_look_at((start_x, 0, 3), (start_x, 0, 0))
            api.build_scene()
            api.set_environment_color((1, 1, 1))
            api.render_frame()
            api.set_camera_look_at((0, 0, 3), (0, 0, 0))
            api.reset_temporal_history()
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            return api._viewer._accum_buffer.numpy().copy(), api._viewer._motion_buffer.numpy().copy()
        finally:
            api.close()

    static, _ = render(0)
    moved, motion = render(1)
    assert np.max(np.abs(motion)) > 1
    np.testing.assert_array_equal(moved, static)


@pytest.mark.parametrize("target", ["lamp", "glass"])
def test_tinted_mirror_matches_regular_path_tracing(target):
    api = _new_gpu_api(max_bounces=10)
    try:
        mirror = api.create_metallic_material((0.5, 0.75, 1.0), roughness=0.0)
        api.add_box((-4, -4, -1), (4, 4, 0), mirror)
        api.set_camera_look_at((0, 0, 1), (0, 0, 0), fov=1)
        if target == "lamp":
            api.scene.add_light_sphere((0, 0, 3), 1, (1, 1, 1), 1)
        else:
            api.add_box((-4, -4, 2), (4, 4, 2.1), api.scene.materials.add_glass())
        api.build_scene()
        api.set_environment_color((0.0,) * 3 if target == "lamp" else (1.0,) * 3)
        api.set_ray_budget(samples_per_frame=16)
        colors = []
        for psr in (False, True):
            api._viewer.use_psr = psr
            api.reset_temporal_history()
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            colors.append(api._viewer._accum_buffer.numpy()[..., :3].mean(axis=(0, 1)))
        np.testing.assert_allclose(colors[0], (0.5, 0.75, 1.0), atol=0.03)
        np.testing.assert_allclose(colors[1], colors[0], atol=0.01)
    finally:
        api.close()


def test_baked_occlusion_preserves_direct_light_across_sample_counts():
    api = _new_gpu_api()
    try:
        api.scene.set_gltf_textures([np.zeros((2, 2, 4), dtype=np.uint8)])
        wall = api.scene.materials.add_gltf_material(
            base_color=(0.8, 0.8, 0.8, 1), metallic=0, specular=0, occlusion_texture={"index": 0}
        )
        api.add_box((-2, -2, -1), (2, 2, 0), wall)
        api.set_camera_look_at((0, 0, 1), (0, 0, 0), fov=1)
        api.scene.add_light_sphere((0, 0, 3), 1.5, (1, 1, 1), 1)
        api.build_scene()
        api.set_environment_color((0.0,) * 3)
        for count in (1, 8):
            api.set_ray_budget(direct_light_samples=count, samples_per_frame=16)
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            assert api._viewer._accum_buffer.numpy()[..., :3].mean() == pytest.approx(0.2, rel=0.02)
    finally:
        api.close()


@pytest.mark.parametrize("offset, thickness", [(0.0, 0.0005), (1000.0, 0.004)])
def test_solid_glass_absorption_at_small_scales(offset, thickness):
    """A lateral translation must not shorten the optical path through a pane."""
    api = _new_gpu_api(max_bounces=10)
    try:
        tint = (0.25, 0.5, 1.0)
        glass = api.scene.materials.add_gltf_material(
            metallic=0.0,
            roughness=0.0,
            transmission=1.0,
            ior=1.5,
            thickness=thickness,
            attenuation_color=tint,
            attenuation_distance=thickness,
        )
        api.add_box((offset - 2, -2, -thickness), (offset + 2, 2, 0), glass)
        api.set_camera_look_at((offset, 0, 1), (offset, 0, 0), fov=1)
        api.build_scene()
        api.set_environment_color((1, 1, 1))
        api.set_ray_budget(samples_per_frame=16)
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        rgb = api._viewer._accum_buffer.numpy()[..., :3].mean(axis=(0, 1))
        # Normal-incidence reflection plus all internally reflected paths in a white environment.
        fresnel = ((1.5 - 1) / (1.5 + 1)) ** 2
        attenuation = np.asarray(tint)
        expected = fresnel + (1 - fresnel) ** 2 * attenuation / (1 - fresnel * attenuation)
        np.testing.assert_allclose(rgb, expected, atol=0.01)
    finally:
        api.close()


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0])
def test_normal_mapped_metal_reflects_white_environment_at_grazing_angles(scale):
    api = _new_gpu_api()
    try:
        # The mapped normal tilts away from the grazing camera. At normal
        # incidence its reflection is valid and the map should be preserved.
        api.scene.set_gltf_textures([np.full((2, 2, 4), (62, 128, 238, 255), dtype=np.uint8)])
        metal = api.scene.materials.add_gltf_material(
            metallic=1.0, roughness=0.1, normal_texture={"index": 0, "scale": scale}
        )
        api.add_box((-10, -10, -1), (10, 10, 0), metal)
        api.build_scene()
        api.set_environment_color((1.0,) * 3)
        api.set_ray_budget(samples_per_frame=16)
        for x in (0.0, 5.0):
            api.set_camera_look_at((x, 0, 1), (0, 0, 0), fov=1)
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            rgb = api._viewer._accum_buffer.numpy()[..., :3]
            assert rgb.mean() == pytest.approx(1.0, abs=0.025)
            guide = api._viewer._normal_roughness_buffer.numpy()[24, 32]
            assert guide[3] == pytest.approx(0.1, abs=0.001)
            n = guide[:3]
            if x == 0.0:
                mapped = np.array([-131 * scale, scale, 221])
                np.testing.assert_allclose(n, mapped / np.linalg.norm(mapped), atol=0.002)
            view = np.array([x, 0, 1]) / np.hypot(x, 1)
            assert 2 * np.dot(n, view) * n[2] - view[2] > 0.06
    finally:
        api.close()


def test_surfaces_beyond_the_sky_depth_are_hit():
    """65504 is the depth written for sky pixels, not a limit on how far rays reach."""
    api = _new_gpu_api()
    try:
        red = api.create_emissive_material((1, 0, 0), intensity=1.0)
        api.add_box((-1.0e5, -1.0e5, -2.0e5), (1.0e5, 1.0e5, -1.0e5), red)
        api.set_camera_look_at((0, 0, 0), (0, 0, -1))
        api.build_scene()
        api.set_environment_color((0, 0, 1))
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        rgb = api._viewer._color_buffer.numpy()[..., :3]
        assert rgb[..., 0].mean() > 0.9  # The sky has no red.
        assert np.median(api.linear_depth_output.numpy()) == pytest.approx(1.0e5, rel=1.0e-3)
    finally:
        api.close()


@pytest.mark.parametrize("count", [1, 8])
def test_distant_sphere_light_is_reached_by_bsdf_rays(count):
    """A sun-like sphere 2e5 units away subtends sin(theta) = 1/2, as in the nearby case."""
    api = _new_gpu_api()
    try:
        wall = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
        api.add_box((-2, -2, -1), (2, 2, 0), wall)
        api.set_camera_look_at((0, 0, 1), (0, 0, 0), fov=1)
        api.scene.add_light_sphere((0, 0, 2.0e5), 1.0e5, (1, 1, 1), 1)
        api.build_scene()
        api.set_environment_color((0, 0, 0))
        api.set_ray_budget(direct_light_samples=count, samples_per_frame=32)
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        assert api._viewer._accum_buffer.numpy()[..., :3].mean() == pytest.approx(0.2, rel=0.02)
    finally:
        api.close()


def test_sphere_light_through_glass_sheet_is_independent_of_light_samples():
    """BSDF rays through a smooth sheet are weighted against light sampling at the wall, not at the sheet."""
    means = []
    for count in (1, 8):
        api = _new_gpu_api()
        try:
            wall = api.create_pbr_material((0.8,) * 3, roughness=1.0, metallic=0.0, specular=0.0)
            api.add_box((-2, -2, -1), (2, 2, 0), wall)
            glass = api.scene.materials.add_glass(ior=1.5)
            sheet = np.asarray(((-10, -10, 1.5), (10, -10, 1.5), (10, 10, 1.5), (-10, 10, 1.5)), dtype=np.float32)
            api.create_instance(
                api.create_mesh(sheet, np.asarray(((0, 1, 2), (0, 2, 3)), np.uint32), material_id=glass)
            )
            api.set_camera_look_at((0, 0, 1), (0, 0, 0), fov=1)
            api.scene.add_light_sphere((0, 0, 3), 1.0, (1, 1, 1), 1)
            api.build_scene()
            api.set_environment_color((0, 0, 0))
            api.set_ray_budget(direct_light_samples=count, samples_per_frame=64)
            api.render_frame()
            wp.synchronize_stream(api.render_stream)
            means.append(api._viewer._accum_buffer.numpy()[..., :3].mean())
        finally:
            api.close()
    assert means[0] > 0.01
    assert means[1] == pytest.approx(means[0], rel=0.02)


def test_depth_follows_a_bound_device_camera():
    api = _new_gpu_api()
    try:
        api.add_box((-50, -50, -1), (50, 50, 0), api.create_diffuse_material((0.8,) * 3))
        api.set_camera_look_at((0, 0, 6), (0, 0, 0))
        api.build_scene()
        api.bind_device_camera(
            wp.array([wp.vec3(0, 0, 10)], dtype=wp.vec3, device="cuda"),
            wp.array([wp.vec3(0, 0, 0)], dtype=wp.vec3, device="cuda"),
        )
        api.render_frame()
        wp.synchronize_stream(api.render_stream)
        depth = api.linear_depth_output.numpy()
        assert depth[depth.shape[0] // 2, depth.shape[1] // 2] == pytest.approx(10.0, rel=1.0e-3)
    finally:
        api.close()


@pytest.mark.parametrize("offset", [0.0, 500.0])
def test_sealed_room_does_not_leak_light_through_wall_seams(offset):
    """Rays leaving a surface near a corner must not skip the adjacent wall and pass through the seam."""
    api = PathTracer(width=64, height=48, denoiser="none", max_bounces=4, samples_per_frame=64, enable_set=False)
    api.initialize()
    try:
        wall = api.create_diffuse_material((0.8, 0.8, 0.8))
        o, w = np.asarray((offset, 0.0, offset)), 0.15
        # Slabs touch along the room's edges, as in box-built interiors. Backface culling is on.
        for lo, hi in (
            ((-2 - w, -w, -2 - w), (2 + w, 0, 2 + w)),
            ((-2 - w, 3, -2 - w), (2 + w, 3 + w, 2 + w)),
            ((-2 - w, 0, -2 - w), (-2, 3, 2 + w)),
            ((2, 0, -2 - w), (2 + w, 3, 2 + w)),
            ((-2, 0, -2 - w), (2, 3, -2)),
            ((-2, 0, 2), (2, 3, 2 + w)),
        ):
            api.add_box(o + lo, o + hi, wall)
        # Look into an upper corner where three seams meet.
        api.set_camera_look_at(o + (0.0, 1.5, 1.5), o + (-2.0, 3.0, -2.0))
        api.build_scene()
        api.set_environment_color((1000.0, 1000.0, 1000.0))
        api.render_frame()
        color = api.viewer._accum_buffer.numpy()[..., :3]
        # A fixed 1 mm ray t_min let rays near every edge skip the adjacent wall (mean 0.33, lines of
        # bright pixels). Only isolated samples exactly on a corner may still slip through float rounding.
        assert color.mean() < 0.05, color.mean()
    finally:
        api.close()
