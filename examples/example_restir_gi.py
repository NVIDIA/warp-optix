# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare one-sample path tracing and ReSTIR GI in a room with a baffled skylight."""

import argparse
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image
from warp_optix.pathtracing import PathTracer


def room(api, lamp, glass=False):
    plaster = api.create_diffuse_material((0.78, 0.76, 0.72))
    clay = api.create_diffuse_material((0.7, 0.16, 0.08))
    metal = api.create_metallic_material((0.88, 0.85, 0.77), roughness=0.15)
    api.add_box((-6, -0.2, -3), (4, 0, 5), plaster)
    api.add_box((-6, 0, -3.2), (4, 4, -3), plaster)
    api.add_box((-6, 0, 5), (4, 4, 5.2), plaster)
    api.add_box((-6.2, 0, -3), (-6, 4, 5), plaster)
    api.add_box((4, 0, -3), (4.2, 4, 5), plaster)
    api.add_box((-2.6, 4, -3), (4, 4.2, 5), plaster)
    api.add_box((-2.8, 0, -3), (-2.6, 2.7, 5), plaster)
    # Overlapping baffles force skylight to bounce before entering the room.
    api.add_box((-4.8, 3.35, -3), (-2.6, 4.2, 5), plaster)
    api.add_box((-1.6, 0, -1.5), (-0.4, 1.6, -0.3), clay)
    api.add_box((0.5, 0, -1.6), (2, 0.7, -0.1), plaster)
    api.add_sphere((1.25, 1.25, -0.85), 0.55, 48, metal)
    if glass:
        pane = api.scene.materials.add_gltf_material(
            metallic=0.0, roughness=0.0, transmission=1.0, ior=1.5, thickness=0.04
        )
        api.add_box((-6, 4, -3), (-4.8, 4.04, 5), pane)
    if lamp:
        api.scene.add_light_sphere((1.9, 3.4, -1), 0.2, (1, 0.68, 0.35), 25)
    api.set_camera_look_at((0, 1.6, 4.5), (0, 1.5, -1))
    api.build_scene()
    api.set_environment_color((12, 15, 21))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lamp", action="store_true")
    parser.add_argument("--glass", action="store_true", help="Glaze the skylight with solid clear glass")
    parser.add_argument("--mode", choices=["none", "dlaa", "balanced"], default="balanced")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--max-bounces", type=int, default=10, help="Path depth budget for both samplers")
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for enabled in (False, True):
        name = "restir" if enabled else "baseline"
        api = PathTracer(
            args.width,
            args.width * 9 // 16,
            denoiser="none" if args.mode == "none" else "dlss",
            dlss_quality="balanced" if args.mode == "none" else args.mode,
            restir_gi=enabled,
            max_bounces=args.max_bounces,
            enable_set=False,
            backface_culling=False,
        )
        api.initialize()
        try:
            room(api, args.lamp, args.glass)
            for _ in range(32):
                api.render_frame()
            if args.mode != "none" and api.active_denoiser != "dlss":
                raise RuntimeError(api.denoiser_error)
            wp.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                api.render_frame()
            wp.synchronize()
            print(name, api.active_denoiser, api.render_resolution, 100 / (time.perf_counter() - start), "fps")
            for step in range(17):
                if step:
                    api.set_camera_look_at((step * 0.04, 1.6, 4.5), (0, 1.5, -1))
                    api.render_frame()
                if step in (0, 16):
                    image = api.get_frame_uint8()[..., :3]
                    Image.fromarray(np.flipud(image)).save(args.output / f"{name}-{step}.png")
        finally:
            api.close()


if __name__ == "__main__":
    main()
