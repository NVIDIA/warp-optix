# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two rooms joined by an ajar door, with the only lamp hidden deep in the back room.

The door swings toward the camera from its right hinge and leaves a narrow gap at its
free edge. Behind it, a baffle wall splits the back room into a corridor along the
door and a far chamber that holds the lamp. Light must bounce in the far chamber,
turn around the end of the baffle, cross the corridor, and slip through the gap.
No surface in the visible room is lit in fewer than three bounces, so direct
light sampling never sees the lamp and short paths stay dark.
"""

import math

import numpy as np

# The visible room spans x in [-3, 3], z in [0, 6]. The back room spans z in [-4, 0] behind the
# dividing wall. A baffle at z = BAFFLE_Z leaves an opening only at its right end.
ROOM_HEIGHT = 3.0
BAFFLE_Z, BAFFLE_END = -1.5, 1.9
WALL = 0.15
DOOR_LEFT, DOOR_RIGHT, DOOR_HEIGHT = -1.6, -0.6, 2.1
DOOR_OPEN_DEGREES = 25.0

# Camera position, yaw and pitch in degrees, and vertical field of view for the example's free camera.
CAMERA = ((2.35, 1.45, 5.6), 212.0, -6.0, 62.0)


def _unit_box() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A unit cube centered at the origin with flat per-face normals."""
    positions, normals, indices = [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = np.zeros(3)
            normal[axis] = sign
            u = np.roll(np.array([0.0, 1.0, 0.0]), axis)
            v = np.cross(normal, u)
            center = normal * 0.5
            base = len(positions)
            for du, dv in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                positions.append(center + u * du + v * dv)
                normals.append(normal)
            indices += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
    )


def _add_door(api, material: int):
    """A door panel hinged at the right jamb and swung open into the visible room."""
    width, thickness = DOOR_RIGHT - DOOR_LEFT, 0.05
    angle = math.radians(DOOR_OPEN_DEGREES)
    positions, indices, normals = _unit_box()
    mesh = api.create_mesh(positions, indices, normals=normals, material_id=material)
    hinge_z = 0.5 * thickness
    center = (
        DOOR_RIGHT - 0.5 * width * math.cos(angle),
        0.5 * DOOR_HEIGHT,
        hinge_z + 0.5 * width * math.sin(angle),
    )
    # A rotation about +y by 180 degrees plus the opening angle points the panel's
    # x axis from the hinge toward -x and +z.
    half = 0.5 * (math.pi + angle)
    rotation = (0.0, math.sin(half), 0.0, math.cos(half))
    api.create_instance_with_transform(mesh, center, rotation, (width, DOOR_HEIGHT, thickness))


def build(api, lamp_intensity: float = 200000.0):
    plaster = api.create_diffuse_material((0.74, 0.72, 0.68))
    wood_floor = api.create_pbr_material((0.46, 0.30, 0.18), roughness=0.38, metallic=0.0)
    painted_door = api.create_pbr_material((0.62, 0.64, 0.60), roughness=0.45, metallic=0.0)
    dark_wood = api.create_pbr_material((0.28, 0.17, 0.10), roughness=0.3, metallic=0.0)
    rug = api.create_diffuse_material((0.55, 0.08, 0.06))
    cushion = api.create_diffuse_material((0.12, 0.22, 0.52))
    copper = api.create_metallic_material((0.95, 0.64, 0.54), roughness=0.18)
    porcelain = api.create_pbr_material((0.85, 0.85, 0.82), roughness=0.12, metallic=0.0)

    h, w = ROOM_HEIGHT, WALL
    # Shared floor and ceiling for both rooms; the back room spans z in [-4, 0].
    api.add_box((-3 - w, -0.1, -4 - w), (3 + w, 0.0, 6 + w), wood_floor)
    api.add_box((-3 - w, h, -4 - w), (3 + w, h + 0.1, 6 + w), plaster)
    # Outer walls.
    api.add_box((-3 - w, 0, -4 - w), (-3, h, 6 + w), plaster)
    api.add_box((3, 0, -4 - w), (3 + w, h, 6 + w), plaster)
    api.add_box((-3, 0, -4 - w), (3, h, -4), plaster)
    api.add_box((-3, 0, 6), (3, h, 6 + w), plaster)
    # Dividing wall with a door opening.
    api.add_box((-3, 0, -w), (DOOR_LEFT, h, 0), plaster)
    api.add_box((DOOR_RIGHT, 0, -w), (3, h, 0), plaster)
    api.add_box((DOOR_LEFT, DOOR_HEIGHT, -w), (DOOR_RIGHT, h, 0), plaster)
    _add_door(api, painted_door)
    # The baffle hides the lamp from the corridor behind the door.
    api.add_box((-3, 0, BAFFLE_Z - w), (BAFFLE_END, h, BAFFLE_Z), plaster)

    # Furniture in the visible room.
    api.add_box((-1.2, 0.0, 1.2), (1.6, 0.01, 3.6), rug)
    api.add_box((-0.2, 0.72, 2.0), (1.4, 0.78, 2.9), dark_wood)
    for x in (-0.12, 1.26):
        for z in (2.06, 2.78):
            api.add_box((x, 0.0, z), (x + 0.06, 0.72, z + 0.06), dark_wood)
    api.add_sphere((0.35, 0.98, 2.45), 0.2, 48, copper)
    api.add_sphere((0.95, 0.9, 2.5), 0.12, 48, porcelain)
    api.add_box((2.1, 0.0, 1.0), (2.9, 0.45, 3.4), cushion)
    api.add_box((2.6, 0.45, 1.0), (2.9, 1.0, 3.4), cushion)

    # The lamp hangs at the far left of the chamber behind the baffle.
    api.scene.add_light_sphere((-2.2, 2.0, -2.9), 0.25, (1.0, 0.78, 0.52), lamp_intensity)
    return CAMERA
