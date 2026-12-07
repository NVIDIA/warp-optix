# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration boundaries between the dependency and supplemental extension."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import optix
import pytest

from warp_optix import _ext, native


def test_packaged_optix_headers_are_all_kernels_need(monkeypatch):
    monkeypatch.delenv("OPTIX_SDK_INCLUDE_DIR", raising=False)
    monkeypatch.delenv("OPTIX_INCLUDE_DIR", raising=False)
    include = Path(native.get_optix_include_dir())
    for name in ("optix.h", "optix_device.h", "OptiX_LICENSE.txt"):
        assert (include / name).is_file(), name
    # No separate OptiX SDK and no CUDA Toolkit headers: every GPU test compiles with only these.
    from warp_optix._src.addon import _HEADER_DIR, build_options

    assert build_options().extra_cuda_include_dirs == [str(_HEADER_DIR), str(include)]


def test_optix_header_lookup_falls_back_to_the_installed_package(monkeypatch, tmp_path):
    backend = import_module("warp_optix._src.backend")
    monkeypatch.setattr(backend, "_package_dir", tmp_path / "source")
    monkeypatch.setattr(backend, "_get_package_dir", lambda: tmp_path / "installed")
    include = tmp_path / "installed" / "include"
    include.mkdir(parents=True)
    (include / "optix.h").touch()
    with pytest.raises(FileNotFoundError, match="missing or incomplete; reinstall"):
        native.get_optix_include_dir()
    (include / "optix_device.h").touch()
    assert Path(native.get_optix_include_dir()) == include


# PyOptiX 9.1.4 omits these OptiX 9.1 values from its enums, and nanobind refuses
# to convert undeclared values, so importing warp-optix declares them.
ADDED_ENUM_VALUES = {
    "GeometryFlags": {"OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING"},
    "PrimitiveType": {
        "OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM",
        "OPTIX_PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE",
        "OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER",
        "OPTIX_PRIMITIVE_TYPE_SPHERE",
        "OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE_ROCAPS",
        "OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE_ROCAPS",
        "OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM_ROCAPS",
        "OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER_ROCAPS",
    },
    # PyOptiX 9.1.4 spells this enum "PmitiveTypeFlags"; there is no PrimitiveTypeFlags.
    "PmitiveTypeFlags": {
        "OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM",
        "OPTIX_PRIMITIVE_TYPE_FLAGS_FLAT_QUADRATIC_BSPLINE",
        "OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER",
        "OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE",
    },
    "PixelFormat": {"OPTIX_PIXEL_FORMAT_FLOAT2", "OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER"},
    "DenoiserModelKind": {
        "OPTIX_DENOISER_MODEL_KIND_TEMPORAL",
        "OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV",
        "OPTIX_DENOISER_MODEL_KIND_UPSCALE2X",
        "OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X",
    },
}


def test_importing_only_adds_missing_enum_values_to_pyoptix(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import optix

def snapshot():
    return {{
        name: (value, dict(vars(value)) if isinstance(value, type) else None)
        for name, value in vars(optix).items()
    }}

before = snapshot()
import warp_optix
from warp_optix import native
assert native.coopVecMatrixConvert and native.moduleCreate
for name in ('DeviceContext', 'Module', 'ProgramGroup', 'Pipeline', 'Denoiser',
             'BuildInputTriangleArray', 'Image2D', 'ModuleCompileOptions'):
    assert getattr(native, name) is getattr(optix, name), name
assert warp_optix._ext.optix_version() == optix.version()
added = {ADDED_ENUM_VALUES!r}
after = snapshot()
assert before.keys() == after.keys(), sorted(before.keys() ^ after.keys())
for name, (value, members) in before.items():
    assert after[name][0] is value, name
    if members is not None:
        new = after[name][1].keys() - members.keys()
        assert new == added.get(name, set()), (name, sorted(new))
        assert members.keys() <= after[name][1].keys(), (name, sorted(members.keys() - after[name][1].keys()))
        for member, attribute in members.items():
            assert after[name][1][member] is attribute, (name, member)
        for member in new:
            assert isinstance(after[name][1][member], value), (name, member)
""",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_added_enum_values_convert_and_registration_is_idempotent():
    _ext.add_missing_enum_values(optix)
    for enum_name, names in ADDED_ENUM_VALUES.items():
        enum = getattr(optix, enum_name)
        for name in names:
            member = getattr(enum, name)
            assert enum(int(member)) is member
            if "ROCAPS" not in name:  # warp-optix spells these values in enums.py
                assert getattr(native, name.removeprefix("OPTIX_")) is member
    image = optix.Image2D()
    image.format = native.PIXEL_FORMAT_FLOAT2
    assert image.format is native.PIXEL_FORMAT_FLOAT2
    optix.BuiltinISOptions(builtinISModuleType=native.PRIMITIVE_TYPE_SPHERE)


def test_enum_registration_rejects_foreign_enum_types():
    other = ModuleType("incompatible_optix")
    other.__dict__.update(optix.__dict__)
    other.PixelFormat = optix.GeometryFlags
    with pytest.raises(ImportError, match="pyoptix 9.1.4 enumerations"):
        _ext.add_missing_enum_values(other)


def test_native_validator_rejects_other_abi_and_sdk():
    other_abi = ModuleType("incompatible_optix")
    other_abi.__dict__.update(optix.__dict__)
    other_abi.DeviceContext = type("DifferentContext", (), {})
    with pytest.raises(ImportError, match="ABI-compatible pyoptix 9.1.4"):
        _ext.validate_pyoptix_bindings(other_abi)
    other_sdk = ModuleType("incompatible_optix")
    other_sdk.__dict__.update(optix.__dict__)
    other_sdk.version = lambda: (9, 0, 0)
    with pytest.raises(ImportError, match="OptiX SDK version mismatch"):
        _ext.validate_pyoptix_bindings(other_sdk)


def test_loading_rejects_other_dependency_version_and_sdk_before_validating(monkeypatch):
    backend = import_module("warp_optix._src.backend")
    monkeypatch.setattr(backend, "version", lambda name: "9.2.0")
    with pytest.raises(ImportError, match="requires pyoptix==9.1.4"):
        backend._load_backend()
    monkeypatch.setattr(backend, "version", lambda name: "9.1.4")

    def validate(upstream):
        raise AssertionError("Bindings validated before checking SDK versions")

    for upstream_sdk, extension_sdk in (((9, 0, 0), (9, 1, 0)), ((9, 1, 0), (9, 0, 0)), ((9, 0, 0), (9, 0, 0))):
        monkeypatch.setattr(optix, "version", lambda sdk=upstream_sdk: sdk)
        extension = SimpleNamespace(optix_version=lambda sdk=extension_sdk: sdk, validate_pyoptix_bindings=validate)
        monkeypatch.setattr(backend, "_extensions", extension)
        with pytest.raises(ImportError, match="OptiX SDK version mismatch") as error:
            backend._load_backend()
        message = str(error.value)
        assert f"pyoptix was compiled with {'.'.join(map(str, upstream_sdk))}" in message
        assert f"warp-optix was compiled with {'.'.join(map(str, extension_sdk))}" in message


def test_supplemental_enums_work_with_dependency_structs():
    curves = native.BuiltinISOptions(builtinISModuleType=native.PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER)
    assert int(curves.builtinISModuleType) == int(native.PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER)
    image = optix.Image2D()
    image.format = native.PIXEL_FORMAT_FLOAT2
    assert int(image.format) == int(native.PIXEL_FORMAT_FLOAT2)
