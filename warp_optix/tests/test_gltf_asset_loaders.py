# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import subprocess

import numpy as np
import pytest
from warp_optix._src.pathtracing.asset_loaders import (
    _build_texture_list,
    _load_gltf_images,
    _load_gltf_json_and_buffers,
)


def test_missing_gltf_image_does_not_shift_texture_sources():
    image = np.zeros((2, 2, 4), dtype=np.float32)
    image[..., 0] = 0.25
    textures = _build_texture_list({"textures": [{"source": 0}, {"source": 1}]}, [None, image])

    np.testing.assert_array_equal(textures[0], np.ones((1, 1, 4), dtype=np.float32))
    assert textures[1] is image


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_gltf_image_normalization_uses_source_bit_depth(monkeypatch, tmp_path, dtype):
    imageio = pytest.importorskip("imageio.v3")
    maximum = np.iinfo(dtype).max
    monkeypatch.setattr(
        imageio,
        "imread",
        lambda _stream: np.full((1, 1, 3), maximum, dtype=dtype),
    )
    images = _load_gltf_images(
        tmp_path,
        {"images": [{"uri": "data:image/png;base64,AA=="}]},
        [],
    )
    np.testing.assert_array_equal(images[0], np.ones((1, 1, 4), dtype=np.float32))


def _write_gltf(path, uri):
    path.write_text(json.dumps({"buffers": [{"uri": uri, "byteLength": 4}]}))


def _link_directory(link, target):
    if os.name == "nt":
        # Junctions do not require Windows developer mode or symlink privileges.
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "New-Item -ItemType Junction -Path $env:WARP_OPTIX_TEST_LINK "
                "-Target $env:WARP_OPTIX_TEST_TARGET | Out-Null",
            ],
            env={**os.environ, "WARP_OPTIX_TEST_LINK": str(link), "WARP_OPTIX_TEST_TARGET": str(target)},
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)


def test_gltf_resources_resolve_inside_asset_directory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "mesh.bin").write_bytes(b"mesh")
    _link_directory(tmp_path / "linked", data)
    scene = tmp_path / "scene.gltf"
    for uri in ("data/../data/mesh.bin", "linked/mesh.bin"):
        _write_gltf(scene, uri)
        _, buffers = _load_gltf_json_and_buffers(scene)
        assert buffers == [b"mesh"]


def test_gltf_resources_cannot_escape_asset_directory(tmp_path):
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"secret")
    asset_dir = tmp_path / "asset"
    asset_dir.mkdir()
    _link_directory(asset_dir / "linked", tmp_path)
    scene = asset_dir / "scene.gltf"
    for uri in ("../secret.bin", "data/../../secret.bin", str(secret), "linked/secret.bin"):
        _write_gltf(scene, uri)
        with pytest.raises(ValueError, match="outside the asset directory"):
            _load_gltf_json_and_buffers(scene)
    if importlib.util.find_spec("imageio") is None:
        return  # Image loading needs the pathtracing extra.
    for uri in ("../secret.bin", "linked/secret.bin"):
        with pytest.raises(ValueError, match="outside the asset directory"):
            _load_gltf_images(scene, {"images": [{"uri": uri}]}, [])


def _write_triangle_gltf(path):
    """One textured triangle facing +Z, instanced once plainly and once mirrored in X."""
    import base64  # noqa: PLC0415

    positions = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.asarray([[0, 0, 1]] * 3, dtype=np.float32)
    # glTF UV origin is the top-left image corner, so the vertex at y=1 has v=0.
    uvs = np.asarray([[0, 65535], [65535, 65535], [0, 0]], dtype=np.uint16)
    indices = np.asarray([0, 1, 2], dtype=np.uint16)
    chunks = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes()]
    offsets = np.cumsum([0] + [len(c) for c in chunks]).tolist()
    data = b"".join(chunks)
    views = [{"buffer": 0, "byteOffset": offsets[i], "byteLength": len(c)} for i, c in enumerate(chunks)]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5123, "normalized": True, "count": 3, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
    ]
    material = {
        "emissiveFactor": [1.0, 0.5, 0.25],
        "extensions": {
            "KHR_materials_emissive_strength": {"emissiveStrength": 4.0},
            "KHR_materials_specular": {"specularFactor": 0.3, "specularColorFactor": [1.0, 0.5, 0.0]},
            "KHR_materials_clearcoat": {"clearcoatFactor": 0.7},
        },
    }
    primitive = {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}
    root = {
        "asset": {"version": "2.0"},
        "buffers": [
            {"uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode(), "byteLength": len(data)}
        ],
        "bufferViews": views,
        "accessors": accessors,
        "materials": [material],
        "meshes": [{"primitives": [primitive]}],
        "nodes": [{"mesh": 0}, {"mesh": 0, "scale": [-1.0, 1.0, 1.0]}],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0,
    }
    path.write_text(json.dumps(root))


def test_gltf_triangle_frame_winding_and_material_extensions(tmp_path):
    from warp_optix._src.pathtracing.asset_loaders import load_scene_from_gltf  # noqa: PLC0415
    from warp_optix._src.pathtracing.scene import Scene  # noqa: PLC0415

    path = tmp_path / "triangle.gltf"
    _write_triangle_gltf(path)
    scene = Scene()

    assert load_scene_from_gltf(scene, path)

    assert len(scene._meshes) == 2
    for mesh in scene._meshes:
        # Normalized uint16 UVs map to [0, 1].
        np.testing.assert_allclose(np.sort(np.unique(mesh.texcoords)), [0.0, 1.0])
        # Mirrored instances keep counter-clockwise front faces that agree with the normals.
        v0, v1, v2 = mesh.vertices[mesh.indices[0]]
        assert np.dot(np.cross(v1 - v0, v2 - v0), mesh.normals[0]) > 0.0
        # Normal-map +Y is image-up; in this layout image-up is world +Y.
        tangent = mesh.tangents[0]
        bitangent = np.cross(mesh.normals[0], tangent[:3]) * tangent[3]
        np.testing.assert_allclose(bitangent, [0.0, 1.0, 0.0], atol=1e-6)

    material = scene.materials._materials[scene._meshes[0].material_id]
    np.testing.assert_allclose(material["emissiveFactor"], [4.0, 2.0, 1.0])
    np.testing.assert_allclose(material["specularFactor"], 0.3)
    np.testing.assert_allclose(material["specularColorFactor"], [1.0, 0.5, 0.0])
    np.testing.assert_allclose(material["clearcoatFactor"], 0.7)
    np.testing.assert_allclose(material["clearcoatRoughness"], 0.0)
