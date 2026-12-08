# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared render guides and stream-ordered OptiX and DLSS denoisers for Warp arrays."""

from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass

import numpy as np
import warp as wp

from warp_optix import _ext, native
from warp_optix._src.context import resolve


@dataclass(frozen=True)
class DenoiserInputs:
    """HDR render buffers, indexed [y, x], shared by the reconstruction backends.

    Normals are world-space float4 (roughness in w); albedo is float4 (RGB
    plus metadata). Motion is float2, current-to-previous in input pixels,
    excluding camera jitter. Optional depth and specular fields describe additional render outputs.
    """

    color: wp.array
    normal: wp.array
    albedo: wp.array
    motion: wp.array
    depth: wp.array | None = None
    specular_albedo: wp.array | None = None
    specular_hit_distance: wp.array | None = None


@wp.kernel(enable_backward=False)
def _prepare_flow(motion: wp.array2d(dtype=wp.vec2), limit: float, flow: wp.array2d(dtype=wp.vec2)):
    y, x = wp.tid()
    # OptiX expects previous-to-current flow, whereas the renderer uses
    # current-to-previous reprojection offsets.
    m = motion[y, x]
    if not (wp.isfinite(m[0]) and wp.isfinite(m[1])):
        m = wp.vec2(0.0)
    # Flow beyond half-float range permanently corrupts the denoiser's history,
    # and flow that leaves the image means the same at any length.
    flow[y, x] = -wp.vec2(wp.clamp(m[0], -limit, limit), wp.clamp(m[1], -limit, limit))


@wp.kernel(enable_backward=False)
def _crop_output(source: wp.array2d(dtype=wp.vec4), output: wp.array2d(dtype=wp.vec4)):
    y, x = wp.tid()
    output[y, x] = source[y, x]


class OptixDenoiser:
    """Temporal denoising, optionally with 2x upscaling, on one CUDA stream.

    ``device``/``stream`` follow the usual contract: neither given uses the
    current device and its current stream; only ``stream`` uses the stream's
    device; only ``device`` uses that device's current stream; both must match.
    Input arrays are borrowed until work on that stream completes. Output and
    history buffers are owned by this object; call close() to release them early.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        upscale: bool = False,
        device: wp.DeviceLike = None,
        stream: wp.Stream | None = None,
        output_size: tuple[int, int] | None = None,
    ):
        if width < 1 or height < 1:
            raise ValueError("Denoiser input dimensions must be positive")
        context, self.stream = resolve(device, stream)
        self.width, self.height = int(width), int(height)
        scale = 2 if upscale else 1
        self.output_width, self.output_height = self.width * scale, self.height * scale
        target_width, target_height = output_size or (
            self.output_width,
            self.output_height,
        )
        if not (
            self.output_width - scale < target_width <= self.output_width
            and self.output_height - scale < target_height <= self.output_height
        ):
            raise ValueError("output_size must match the denoised size, allowing one cropped pixel for 2x upscaling")
        self._denoiser = None
        self._history_valid = False
        self._bindings = [None, None]
        self._parity = 0
        self._stream_handle = int(self.stream.cuda_stream)
        model = native.DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X if upscale else native.DENOISER_MODEL_KIND_TEMPORAL_AOV
        options = native.DenoiserOptions()
        options.guideAlbedo = 1
        options.guideNormal = 1
        device = self.stream.device
        with wp.ScopedStream(self.stream):
            try:
                self._denoiser = context.native.denoiserCreate(model, options)
                sizes = self._denoiser.computeMemoryResources(self.width, self.height)
                average_color_size, guide_pixel_size = _ext.denoiser_temporal_sizes(sizes)
                self._state = wp.empty(sizes.stateSizeInBytes, dtype=wp.uint8, device=device)
                self._scratch_size = max(sizes.withoutOverlapScratchSizeInBytes, average_color_size)
                # 2x upscaling from 1080p needs over 2 GiB of scratch, more elements than a uint8 array can hold.
                self._scratch = wp.empty((self._scratch_size + 7) // 8, dtype=wp.uint64, device=device)
                self._average_color = wp.empty(3, dtype=wp.float32, device=device)
                self._params = native.DenoiserParams()
                self._params.hdrAverageColor = self._average_color.ptr
                self._flow = wp.empty((self.height, self.width), dtype=wp.vec2, device=device)
                shape = (self.output_height, self.output_width)
                self._output = wp.zeros(shape, dtype=wp.vec4, device=device)
                self._previous_output = wp.zeros(shape, dtype=wp.vec4, device=device)
                self._cropped_output = (
                    wp.empty((target_height, target_width), dtype=wp.vec4, device=device)
                    if (target_height, target_width) != shape
                    else None
                )
                self._guide_pixel_size = int(guide_pixel_size)
                guide_size = self.output_width * self.output_height * self._guide_pixel_size
                self._previous_guide = wp.zeros(guide_size, dtype=wp.uint8, device=device)
                self._output_guide = wp.zeros(guide_size, dtype=wp.uint8, device=device)
                self._denoiser.setup(
                    int(self.stream.cuda_stream),
                    self.width,
                    self.height,
                    self._state.ptr,
                    self._state.size,
                    self._scratch.ptr,
                    self._scratch_size,
                )
            except Exception:
                self.close()
                raise

    def _image(self, array, pixel_format, *, pixel_stride=None, width=None, height=None):
        image = native.Image2D()
        image.data = array.ptr
        image.width = self.width if width is None else width
        image.height = self.height if height is None else height
        image.pixelStrideInBytes = array.strides[1] if pixel_stride is None else pixel_stride
        image.rowStrideInBytes = array.strides[0] if pixel_stride is None else image.width * pixel_stride
        image.format = pixel_format
        return image

    def _bind(self, inputs: DenoiserInputs):
        for name, dtype in (
            ("color", wp.vec4),
            ("normal", wp.vec4),
            ("albedo", wp.vec4),
            ("motion", wp.vec2),
        ):
            array = getattr(inputs, name)
            if array.shape != (self.height, self.width) or array.dtype != dtype:
                raise ValueError(f"{name} must be a {dtype.__name__} array of shape {(self.height, self.width)}")
            if array.device != self.stream.device or not array.is_contiguous:
                raise ValueError(f"{name} must be contiguous on {self.stream.device}")
        guides = native.DenoiserGuideLayer()
        guides.albedo = self._image(inputs.albedo, native.PIXEL_FORMAT_FLOAT3)
        guides.normal = self._image(inputs.normal, native.PIXEL_FORMAT_FLOAT3)
        guides.flow = self._image(self._flow, native.PIXEL_FORMAT_FLOAT2)
        _ext.set_internal_guide_layers(
            guides,
            *(
                self._image(
                    buffer,
                    native.PIXEL_FORMAT_INTERNAL_GUIDE_LAYER,
                    pixel_stride=self._guide_pixel_size,
                    width=self.output_width,
                    height=self.output_height,
                )
                for buffer in (self._previous_guide, self._output_guide)
            ),
        )
        layer = native.DenoiserLayer()
        layer.input = self._image(inputs.color, native.PIXEL_FORMAT_FLOAT4)
        layer.output = self._image(
            self._output,
            native.PIXEL_FORMAT_FLOAT4,
            width=self.output_width,
            height=self.output_height,
        )
        layer.previousOutput = self._image(
            self._previous_output,
            native.PIXEL_FORMAT_FLOAT4,
            width=self.output_width,
            height=self.output_height,
        )
        flow = wp.launch(
            _prepare_flow,
            dim=(self.height, self.width),
            inputs=[inputs.motion, float(max(self.width, self.height)), self._flow],
            device=self.stream.device,
            record_cmd=True,
        )
        crop = None
        if self._cropped_output is not None:
            crop = wp.launch(
                _crop_output,
                dim=self._cropped_output.shape,
                inputs=[self._output, self._cropped_output],
                device=self.stream.device,
                record_cmd=True,
            )
        key = (inputs.color, inputs.normal, inputs.albedo, inputs.motion)
        return key, guides, layer, flow, crop

    def apply(self, inputs: DenoiserInputs, *, reset=False):
        """Queue denoising and return the owned float4 Warp output array."""
        if self._denoiser is None:
            raise RuntimeError("OptiX denoiser is closed")
        # Recorded launches and native OptiX calls may change the current CUDA context.
        # Preserve the caller's context without adding stream synchronization on every frame.
        with wp.ScopedDevice(self.stream.device):
            return self._apply(inputs, reset=reset)

    def _apply(self, inputs: DenoiserInputs, *, reset):
        # Output and history buffers swap every call, so each parity keeps its own native bindings.
        binding = self._bindings[self._parity]
        if (
            binding is None
            or binding[0][0] is not inputs.color
            or binding[0][1] is not inputs.normal
            or binding[0][2] is not inputs.albedo
            or binding[0][3] is not inputs.motion
        ):
            binding = self._bindings[self._parity] = self._bind(inputs)
        _, guides, layer, flow, crop = binding
        stream = self._stream_handle
        if reset or not self._history_valid:
            with wp.ScopedStream(self.stream):
                self._previous_guide.zero_()
                self._previous_output.zero_()
            self._history_valid = False
        flow.launch(self.stream)
        _ext.set_temporal_mode_use_previous_layers(self._params, int(self._history_valid))
        self._denoiser.computeAverageColor(
            stream,
            layer.input,
            self._average_color.ptr,
            self._scratch.ptr,
            self._scratch_size,
        )
        self._denoiser.invoke(
            stream,
            self._params,
            self._state.ptr,
            self._state.size,
            guides,
            layer,
            1,
            0,
            0,
            self._scratch.ptr,
            self._scratch_size,
        )
        result = self._output
        self._output, self._previous_output = self._previous_output, self._output
        self._output_guide, self._previous_guide = self._previous_guide, self._output_guide
        self._parity ^= 1
        self._history_valid = True
        if crop is not None:
            crop.launch(self.stream)
            result = self._cropped_output
        return result

    def close(self):
        """Finish queued work and destroy the native denoiser."""
        if self._denoiser is not None:
            wp.synchronize_stream(self.stream)
            self._denoiser.destroy()
            self._denoiser = None
            self._history_valid = False
            self._bindings = [None, None]
            for name in (
                "_state",
                "_scratch",
                "_average_color",
                "_flow",
                "_output",
                "_previous_output",
                "_cropped_output",
                "_previous_guide",
                "_output_guide",
            ):
                setattr(self, name, None)

    def __del__(self):
        with suppress(Exception):
            self.close()


# ---------------------------------------------------------------------------
# DLSS Ray Reconstruction
# ---------------------------------------------------------------------------

# DlssDenoiser quality names -> native DlssPerfQuality members. "dlaa" denoises
# at full resolution; the others render below the output size and upscale.
DLSS_QUALITY_MODES = {
    "dlaa": "DLAA",
    "max_quality": "MAX_QUALITY",
    "balanced": "BALANCED",
    "max_perf": "MAX_PERF",
    "ultra_performance": "ULTRA_PERFORMANCE",
}


_GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
# NGX identity passed at initialization; None keeps the extension's default.
_dlss_identity: dict[str, str] = {}


def set_dlss_project_id(project_id: str, engine_version: str = "1.0.0") -> None:
    """Identify your application to NGX with its own project ID.

    By default warp-optix initializes NGX with its own project ID, shared by
    every application built on it. Applications that enable DLSS should pass
    a GUID of their own (for example ``str(uuid.uuid4())``, generated once and
    kept fixed) so that NVIDIA can tell them apart. NGX is initialized once per
    process, so call this before creating any DLSS denoiser.
    """
    project_id = str(project_id).strip()
    if not _GUID.fullmatch(project_id):
        raise ValueError("project_id must be a GUID such as 'a0f57b54-1daf-4934-90ae-c4035c19df04'")
    _dlss_identity.update(projectId=project_id, engineVersion=str(engine_version))


def dlss_rr_requirements(device=None, *, feature_search_path: str | None = None) -> dict:
    """Ask the driver whether DLSS Ray Reconstruction can run on a CUDA device.

    Returns a dict with ``supported`` and diagnostics. Never raises for missing
    support: builds without DLSS, systems without the NGX driver library, and
    drivers older than R620 (which do not ship the Ray Reconstruction runtime)
    all report ``supported=False`` with a ``reason``.
    """
    if not getattr(native, "DLSS_ENABLED", False):
        return {"supported": False, "reason": "warp-optix was built without DLSS (WARP_OPTIX_ENABLE_DLSS=OFF)"}
    device = wp.get_device(device if device is not None else "cuda")
    if not device.is_cuda:
        return {"supported": False, "reason": "DLSS Ray Reconstruction requires a CUDA device"}
    info = dict(
        native.dlssRRQueryRequirements(
            cudaDevice=device.ordinal, featureSearchPath=feature_search_path or "", **_dlss_identity
        )
    )
    if not info["supported"]:
        info["reason"] = (
            f"driver reports DLSS Ray Reconstruction unsupported ({info['result_string']}); "
            "the built-in runtime requires an NVIDIA driver R620 or newer"
        )
    return info


def dlss_rr_available(device=None, *, feature_search_path: str | None = None) -> bool:
    """Return whether DLSS Ray Reconstruction can run on a CUDA device."""
    return bool(dlss_rr_requirements(device, feature_search_path=feature_search_path)["supported"])


def _dlss_quality(name: str):
    if name not in DLSS_QUALITY_MODES:
        raise ValueError(f"quality must be one of {sorted(DLSS_QUALITY_MODES)}")
    return getattr(native.DlssPerfQuality, DLSS_QUALITY_MODES[name])


def _column_major(matrix) -> list[float]:
    m = np.asarray(matrix, dtype=np.float32)
    if m.shape != (4, 4):
        raise ValueError("view and projection matrices must be 4x4")
    return m.T.reshape(-1).tolist()


class DlssDenoiser:
    """DLSS Ray Reconstruction: denoising, optionally with upscaling, on one CUDA stream.

    Uses the NGX runtime that ships with the NVIDIA driver (R620+); warp-optix
    distributes no DLSS binary. The bindings are the ``warp_optix._dlss``
    extension, which contains portions of the NVIDIA DLSS SDK and is licensed
    under the NVIDIA RTX SDKs License (see THIRD_PARTY_NOTICES.txt).

    ``width``/``height`` are the render (input) size and ``output_size`` the
    reconstructed size. Omit both render dimensions and pass ``output_size``
    to use the recommended render size for the quality mode. With neither
    ``device`` nor ``stream`` given, the denoiser uses the current CUDA device
    and its current stream. A supplied stream must match any supplied device.
    ``feature_search_path`` names a folder with an
    application-supplied ``nvngx_dlssd`` library that takes precedence over the
    driver's; distributing that library is governed by your own DLSS SDK
    license, and its NVIDIA signature must stay intact. The feature search
    path and logging settings are applied when the process first initializes NGX.

    Inputs are copied into owned CUDA textures. DLSS needs every guide of
    :class:`DenoiserInputs`, including ``depth`` (linear view depth) and
    ``specular_albedo``; ``specular_hit_distance`` is optional.
    """

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        output_size: tuple[int, int] | None = None,
        quality: str = "balanced",
        preset: str = "F",
        device=None,
        stream: wp.Stream | None = None,
        feature_search_path: str | None = None,
        enable_logging: bool = False,
    ):
        self._denoiser = None
        self._context = None
        self._textures = {}
        self._output_texture = None
        self._output = None
        if not getattr(native, "DLSS_ENABLED", False):
            raise RuntimeError("warp-optix was built without DLSS; rebuild with WARP_OPTIX_ENABLE_DLSS=ON")
        if width is None or height is None:
            if width is not None or height is not None or output_size is None:
                raise ValueError("Specify both render dimensions or provide only output_size")
        else:
            width, height = int(width), int(height)
            if width < 1 or height < 1:
                raise ValueError("Denoiser input dimensions must be positive")
            if output_size is None:
                output_size = (width, height)
        self.output_width, self.output_height = map(int, output_size)
        if min(self.output_width, self.output_height) < 1:
            raise ValueError("Denoiser output dimensions must be positive")
        if width is not None and height is not None and (self.output_width < width or self.output_height < height):
            raise ValueError("output_size must be at least the render size")
        quality_value = _dlss_quality(quality)
        if stream is not None:
            if device is not None and wp.get_device(device) != stream.device:
                raise ValueError("Stream and device must be the same CUDA device")
            self.stream = stream
        else:
            self.stream = wp.get_stream(device if device is not None else "cuda")
        self.device = self.stream.device
        with wp.ScopedStream(self.stream):
            try:
                self._context = native.DlssRRContext()
                self._context.init(
                    featureSearchPath=feature_search_path or "", enableLogging=enable_logging, **_dlss_identity
                )
                if not self._context.isDlssRRAvailable():
                    raise RuntimeError(
                        "DLSS Ray Reconstruction is not available; the driver's built-in runtime "
                        "requires an NVIDIA driver R620 or newer"
                    )
                if width is None:
                    width, height = self._optimal_render_size(
                        self._context, self.output_width, self.output_height, quality_value
                    )
                self.width, self.height = width, height
                info = native.DlssRRInitInfo()
                info.inputWidth, info.inputHeight = self.width, self.height
                info.outputWidth, info.outputHeight = self.output_width, self.output_height
                info.quality = quality_value
                info.preset = getattr(native.RayReconstructionHintRenderPreset, preset)
                # Motion vectors exclude jitter and are given at render resolution;
                # radiance is linear HDR and depth is linear view distance.
                info.mvJittered = False
                info.lowResolutionMotionVectors = True
                info.isContentHDR = True
                self._denoiser = self._context.initDlssRR(info, int(self.stream.cuda_stream))

                resource = native.DlssRRResource
                for name, channels, slot in (
                    ("color", 4, resource.RESOURCE_COLOR_IN),
                    ("albedo", 4, resource.RESOURCE_DIFFUSE_ALBEDO),
                    ("specular_albedo", 4, resource.RESOURCE_SPECULAR_ALBEDO),
                    ("normal", 4, resource.RESOURCE_NORMALROUGHNESS),
                    ("motion", 2, resource.RESOURCE_MOTIONVECTOR),
                    ("depth", 1, resource.RESOURCE_LINEARDEPTH),
                    ("specular_hit_distance", 1, resource.RESOURCE_SPECULAR_HITDISTANCE),
                ):
                    texture = wp.Texture2D(
                        width=self.width,
                        height=self.height,
                        num_channels=channels,
                        dtype=wp.float32,
                        device=self.device,
                    )
                    self._textures[name] = texture
                    self._denoiser.setResource(slot, texture.cuda_texture)
                self._output_texture = wp.Texture2D(
                    width=self.output_width,
                    height=self.output_height,
                    num_channels=4,
                    dtype=wp.float32,
                    device=self.device,
                    surface_access=True,
                )
                self._denoiser.setResource(resource.RESOURCE_COLOR_OUT, self._output_texture.cuda_surface)
                self._output = wp.zeros((self.output_height, self.output_width), dtype=wp.vec4, device=self.device)
            except BaseException:
                self.close()
                raise

    @staticmethod
    def _optimal_render_size(context, width: int, height: int, quality) -> tuple[int, int]:
        if quality == native.DlssPerfQuality.DLAA:
            return width, height
        sizes = context.querySupportedDlssInputSizes(width, height, quality)
        render_width, render_height = int(sizes.optimalWidth), int(sizes.optimalHeight)
        if not (0 < render_width <= width and 0 < render_height <= height):
            raise RuntimeError(
                f"DLSS recommended an invalid render size ({render_width}, {render_height}) "
                f"for output size ({width}, {height})"
            )
        return render_width, render_height

    @staticmethod
    def optimal_render_size(
        output_size: tuple[int, int], quality: str = "balanced", *, feature_search_path: str | None = None
    ) -> tuple[int, int]:
        """Return the render size DLSS recommends for an output size and quality mode."""
        if quality == "dlaa":
            return int(output_size[0]), int(output_size[1])
        quality_value = _dlss_quality(quality)
        with wp.ScopedDevice("cuda"):
            context = native.DlssRRContext()
            context.init(featureSearchPath=feature_search_path or "", **_dlss_identity)
            try:
                return DlssDenoiser._optimal_render_size(
                    context, int(output_size[0]), int(output_size[1]), quality_value
                )
            finally:
                context.deinit()

    def apply(
        self,
        inputs: DenoiserInputs,
        *,
        view_matrix,
        projection_matrix,
        jitter: tuple[float, float] = (0.0, 0.0),
        reset: bool = False,
    ) -> wp.array:
        """Reconstruct one frame; returns the owned ``(out_h, out_w)`` vec4 output.

        ``view_matrix``/``projection_matrix`` are row-major 4x4 world-to-view and
        view-to-clip matrices. ``jitter`` is the sub-pixel offset of this frame in
        render pixels, as DLSS defines it. Set ``reset`` after a camera cut. The
        output is overwritten by the next call.
        """
        if self._denoiser is None:
            raise RuntimeError("DlssDenoiser is closed")
        shape = (self.height, self.width)
        for name in ("color", "normal", "albedo", "motion", "depth", "specular_albedo"):
            value = getattr(inputs, name)
            if value is None:
                raise ValueError(f"DLSS Ray Reconstruction requires inputs.{name}")
            if value.shape != shape:
                raise ValueError(f"inputs.{name} must have shape {shape}")
        with wp.ScopedStream(self.stream):
            for name, texture in self._textures.items():
                value = getattr(inputs, name)
                if value is not None:
                    texture.copy_from(value)
            self._denoiser.denoise(
                self.width,
                self.height,
                float(jitter[0]),
                float(jitter[1]),
                _column_major(view_matrix),
                _column_major(projection_matrix),
                bool(reset),
            )
            self._output_texture.copy_to(self._output)
        return self._output

    def close(self):
        """Finish queued work and release the DLSS feature and its textures."""
        if self._denoiser is not None or self._context is not None:
            wp.synchronize_stream(self.stream)
            with wp.ScopedStream(self.stream):
                if self._denoiser is not None:
                    self._denoiser.deinit()
                    self._denoiser = None
                if self._context is not None:
                    self._context.deinit()
                    self._context = None
        self._textures = {}
        self._output_texture = None
        self._output = None

    def __del__(self):
        with suppress(Exception):
            self.close()
