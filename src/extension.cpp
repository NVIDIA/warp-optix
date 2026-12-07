// Copyright (c) 2022 NVIDIA CORPORATION All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Supplemental bindings only. Standard OptiX bindings come from pyoptix.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#define NOMINMAX
#include <optix.h>
static_assert(OPTIX_VERSION == 90100, "OptiX SDK version mismatch: the PyOptiX wrapper bridge requires OptiX 9.1.0");
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
#define PYOPTIX_CHECK(call)                                                                                            \
    do {                                                                                                               \
        OptixResult result = (call);                                                                                   \
        if (result != OPTIX_SUCCESS)                                                                                   \
            throw std::runtime_error(optixGetErrorString(result));                                                     \
    } while (0)
#include "pyoptix_compat.h"

namespace {
nb::tuple optix_version() {
    return nb::make_tuple(OPTIX_VERSION / 10000, (OPTIX_VERSION % 10000) / 100, OPTIX_VERSION % 100);
}

void ensure_optix_initialized() {
    static std::once_flag initialized;
    std::call_once(initialized, [] { PYOPTIX_CHECK(optixInit()); });
}

size_t checked_add(size_t a, size_t b, const char* what) {
    if (a > SIZE_MAX - b)
        throw nb::value_error((std::string(what) + " overflows the address space").c_str());
    return a + b;
}

size_t checked_mul(size_t a, size_t b, const char* what) {
    if (a != 0 && b > SIZE_MAX / a)
        throw nb::value_error((std::string(what) + " overflows the address space").c_str());
    return a * b;
}

// Bytes touched from `base` by `numNetworks` networks of `layers`, spaced `stride` apart.
size_t network_extent(const std::vector<OptixCoopVecMatrixDescription>& layers, size_t stride, unsigned int numNetworks,
                      const char* what) {
    size_t layerEnd = 0;
    for (const OptixCoopVecMatrixDescription& layer : layers)
        layerEnd = std::max(layerEnd, checked_add(layer.offsetInBytes, layer.sizeInBytes, what));
    return checked_add(checked_mul(numNetworks - 1, stride, what), layerEnd, what);
}

// Raw device pointers arrive from Python as integers, so verify that they lie in a
// live CUDA allocation that covers `requiredBytes` before OptiX reads or writes them.
// The driver is resolved at runtime, like OptiX itself, so that building needs only
// cuda.h and the wheel links no CUDA library. Warp has already loaded the driver.
using PointerGetAttributeFn = CUresult(CUDAAPI*)(void*, CUpointer_attribute, CUdeviceptr);

PointerGetAttributeFn pointer_get_attribute() {
    static const PointerGetAttributeFn function = [] {
#ifdef _WIN32
        HMODULE driver = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return driver ? reinterpret_cast<PointerGetAttributeFn>(GetProcAddress(driver, "cuPointerGetAttribute"))
                      : nullptr;
#else
        void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        return driver ? reinterpret_cast<PointerGetAttributeFn>(dlsym(driver, "cuPointerGetAttribute")) : nullptr;
#endif
    }();
    if (!function)
        throw std::runtime_error("Cannot load cuPointerGetAttribute from the NVIDIA driver library");
    return function;
}

void require_device_range(uintptr_t ptr, size_t requiredBytes, const char* name) {
    CUdeviceptr rangeStart = 0;
    size_t rangeSize = 0;
    const CUdeviceptr devicePtr = static_cast<CUdeviceptr>(ptr);
    const PointerGetAttributeFn getAttribute = pointer_get_attribute();
    if (getAttribute(&rangeStart, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, devicePtr) != CUDA_SUCCESS ||
        getAttribute(&rangeSize, CU_POINTER_ATTRIBUTE_RANGE_SIZE, devicePtr) != CUDA_SUCCESS)
        throw nb::value_error((std::string(name) + " is not a CUDA device allocation").c_str());
    const size_t available = static_cast<size_t>(rangeStart + rangeSize - devicePtr);
    if (requiredBytes > available)
        throw nb::value_error((std::string(name) + " requires " + std::to_string(requiredBytes) +
                               " bytes but its allocation has " + std::to_string(available) +
                               " bytes after the pointer")
                                  .c_str());
}
} // namespace

namespace warp_optix_ext {

size_t coopVecMatrixComputeSize(const pyoptix::DeviceContext& context, unsigned int N, unsigned int K,
                                OptixCoopVecElemType elementType, OptixCoopVecMatrixLayout layout,
                                size_t rowColumnStrideInBytes) {
    ensure_optix_initialized();
    if (N == 0 || K == 0)
        throw nb::value_error("Cooperative-vector matrix dimensions must be non-zero");

    size_t sizeInBytes = 0;
    PYOPTIX_CHECK(optixCoopVecMatrixComputeSize(context.deviceContext, N, K, elementType, layout,
                                                rowColumnStrideInBytes, &sizeInBytes));
    return sizeInBytes;
}

void coopVecMatrixConvert(const pyoptix::DeviceContext& context, uintptr_t stream,
                          const std::vector<OptixCoopVecMatrixDescription>& inputLayers, uintptr_t inputNetworks,
                          const std::vector<OptixCoopVecMatrixDescription>& outputLayers, uintptr_t outputNetworks,
                          size_t inputNetworkStrideInBytes, size_t outputNetworkStrideInBytes,
                          unsigned int numNetworks) {
    ensure_optix_initialized();
    if (numNetworks == 0)
        throw nb::value_error("numNetworks must be non-zero");
    if (inputLayers.empty())
        throw nb::value_error("inputLayers must contain at least one matrix description");
    if (inputLayers.size() != outputLayers.size())
        throw nb::value_error("inputLayers and outputLayers must have the same length");
    if (inputNetworks == 0 || outputNetworks == 0)
        throw nb::value_error("inputNetworks and outputNetworks must be non-zero CUDA device pointers");
    if (numNetworks > 1 && (inputNetworkStrideInBytes == 0 || outputNetworkStrideInBytes == 0))
        throw nb::value_error("network strides must be non-zero when numNetworks is greater than one");
    if (inputNetworkStrideInBytes % 64 != 0 || outputNetworkStrideInBytes % 64 != 0)
        throw nb::value_error("cooperative-vector network strides must be multiples of 64 bytes");
    if (inputLayers.size() > UINT_MAX)
        throw nb::value_error("too many cooperative-vector matrix descriptions");

    for (size_t i = 0; i < inputLayers.size(); ++i) {
        const OptixCoopVecMatrixDescription& input = inputLayers[i];
        const OptixCoopVecMatrixDescription& output = outputLayers[i];
        if (input.N == 0 || input.K == 0 || output.N == 0 || output.K == 0)
            throw nb::value_error("cooperative-vector matrix dimensions must be non-zero");
        if (input.N != output.N || input.K != output.K)
            throw nb::value_error("input and output matrix dimensions must match");
        if (input.sizeInBytes == 0 || output.sizeInBytes == 0)
            throw nb::value_error("cooperative-vector matrix sizes must be non-zero");
        if ((inputNetworks % 64 + input.offsetInBytes % 64) % 64 != 0)
            throw nb::value_error("each input matrix address must be 64-byte aligned");
        if ((outputNetworks % 64 + output.offsetInBytes % 64) % 64 != 0)
            throw nb::value_error("each output matrix address must be 64-byte aligned");
    }

    require_device_range(inputNetworks,
                         network_extent(inputLayers, inputNetworkStrideInBytes, numNetworks, "input network extent"),
                         "inputNetworks");
    require_device_range(outputNetworks,
                         network_extent(outputLayers, outputNetworkStrideInBytes, numNetworks, "output network extent"),
                         "outputNetworks");

    OptixNetworkDescription inputDescription{const_cast<OptixCoopVecMatrixDescription*>(inputLayers.data()),
                                             static_cast<unsigned int>(inputLayers.size())};
    OptixNetworkDescription outputDescription{const_cast<OptixCoopVecMatrixDescription*>(outputLayers.data()),
                                              static_cast<unsigned int>(outputLayers.size())};

    OptixResult result;
    {
        nb::gil_scoped_release release;
        result = optixCoopVecMatrixConvert(context.deviceContext, reinterpret_cast<CUstream>(stream), numNetworks,
                                           &inputDescription, static_cast<CUdeviceptr>(inputNetworks),
                                           inputNetworkStrideInBytes, &outputDescription,
                                           static_cast<CUdeviceptr>(outputNetworks), outputNetworkStrideInBytes);
    }
    if (result != OPTIX_SUCCESS)
        throw std::runtime_error(optixGetErrorString(result));
}

} // namespace warp_optix_ext

namespace {

template <typename T> void require_upstream_type(nb::handle cls) {
    // Every PyOptiX type reaches this extension through nanobind's shared type
    // registry, which only links modules built with compatible nanobind ABIs.
    const nb::handle registered = nb::type<T>();
    if (!registered.is_valid() || !registered.is(cls) || nb::type_size(registered) != sizeof(T)) {
        throw nb::import_error("warp-optix requires ABI-compatible pyoptix 9.1.4 bindings. "
                               "Rebuild pyoptix and warp-optix using compatible nanobind versions and C++ ABIs.");
    }
}

// PyOptiX declares only part of each OptiX 9.1 enumeration, and nanobind converts
// only declared members. Add the values warp-optix passes to PyOptiX under their
// full C names, which no upstream member uses: PyOptiX 9.1.4 already declares
// DENOISER_MODEL_KIND_TEMPORAL_AOV, but with the value of the AOV model.
template <typename E> void add_enum_value(nb::handle cls, const char* name, E value) {
    if (!nb::type<E>().is(cls))
        throw nb::import_error("warp-optix requires the pyoptix 9.1.4 enumerations.");
    const nb::int_ key(static_cast<int64_t>(value));
    if (nb::borrow<nb::dict>(cls.attr("_value2member_map_")).contains(key))
        return;
    // nanobind aborts rather than raising on a duplicate member name.
    if (nb::hasattr(cls, name))
        throw nb::import_error((std::string("pyoptix already defines ") + name + " with another value.").c_str());
    NB_CALL(enum_append)(cls.ptr(), name, static_cast<int64_t>(value), nullptr, nullptr);
}

void add_missing_enum_values(nb::module_ upstream) {
#define WARP_OPTIX_ADD(cls, value) add_enum_value(upstream.attr(cls), #value, value)
    WARP_OPTIX_ADD("GeometryFlags", OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_SPHERE);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE_ROCAPS);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE_ROCAPS);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM_ROCAPS);
    WARP_OPTIX_ADD("PrimitiveType", OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER_ROCAPS);
    // PyOptiX 9.1.4 spells this enum "PmitiveTypeFlags"; there is no PrimitiveTypeFlags.
    WARP_OPTIX_ADD("PmitiveTypeFlags", OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM);
    WARP_OPTIX_ADD("PmitiveTypeFlags", OPTIX_PRIMITIVE_TYPE_FLAGS_FLAT_QUADRATIC_BSPLINE);
    WARP_OPTIX_ADD("PmitiveTypeFlags", OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER);
    WARP_OPTIX_ADD("PmitiveTypeFlags", OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE);
    WARP_OPTIX_ADD("PixelFormat", OPTIX_PIXEL_FORMAT_FLOAT2);
    WARP_OPTIX_ADD("PixelFormat", OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER);
    WARP_OPTIX_ADD("DenoiserModelKind", OPTIX_DENOISER_MODEL_KIND_TEMPORAL);
    WARP_OPTIX_ADD("DenoiserModelKind", OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV);
    WARP_OPTIX_ADD("DenoiserModelKind", OPTIX_DENOISER_MODEL_KIND_UPSCALE2X);
    WARP_OPTIX_ADD("DenoiserModelKind", OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X);
#undef WARP_OPTIX_ADD
}

void sync_module_options(pyoptix::ModuleCompileOptions& options) {
    // Upstream 9.1.4's sync() returns before forwarding this metadata.
    options.boundValues.clear();
    options.boundValues.reserve(options.pyboundValues.size());
    for (auto& value : options.pyboundValues) {
        value.sync();
        options.boundValues.push_back(value.entry);
    }
    options.options.boundValues = options.boundValues.empty() ? nullptr : options.boundValues.data();
    options.options.numBoundValues = static_cast<unsigned int>(options.boundValues.size());
    options.payloadTypes.clear();
    options.payloadTypes.reserve(options.pypayloadTypes.size());
    for (auto& payload : options.pypayloadTypes) {
        payload.sync();
        options.payloadTypes.push_back(payload.payload_type);
    }
    options.options.payloadTypes = options.payloadTypes.empty() ? nullptr : options.payloadTypes.data();
    options.options.numPayloadTypes = static_cast<unsigned int>(options.payloadTypes.size());
}

void validate_pyoptix_bindings(nb::module_ upstream) {
    const nb::object upstream_version = upstream.attr("version")();
    if (!upstream_version.equal(optix_version())) {
        throw nb::import_error((std::string("OptiX SDK version mismatch: pyoptix was compiled with ") +
                                nb::str(upstream_version).c_str() + ", but warp-optix was compiled with " +
                                nb::str(optix_version()).c_str() +
                                ". Rebuild both packages with matching OptiX headers.")
                                   .c_str());
    }
    // Validate all shared layouts before any upstream object reaches this
    // extension. PyOptiX remains the sole owner of these native types.
    require_upstream_type<pyoptix::DeviceContext>(upstream.attr("DeviceContext"));
    require_upstream_type<pyoptix::PipelineCompileOptions>(upstream.attr("PipelineCompileOptions"));
    require_upstream_type<pyoptix::ModuleCompileBoundValueEntry>(upstream.attr("ModuleCompileBoundValueEntry"));
    require_upstream_type<pyoptix::PayloadType>(upstream.attr("PayloadType"));
    require_upstream_type<pyoptix::ModuleCompileOptions>(upstream.attr("ModuleCompileOptions"));
    require_upstream_type<OptixDenoiserGuideLayer>(upstream.attr("DenoiserGuideLayer"));
    require_upstream_type<OptixDenoiserParams>(upstream.attr("DenoiserParams"));
    require_upstream_type<OptixDenoiserSizes>(upstream.attr("DenoiserSizes"));
    require_upstream_type<OptixImage2D>(upstream.attr("Image2D"));

    // Sizes alone cannot detect reordered members. setAllowClusteredGeometry writes
    // through the mirrored PipelineCompileOptions, so also check its field placement.
    nb::object probe = upstream.attr("PipelineCompileOptions")(nb::arg("numPayloadValues") = 5,
                                                               nb::arg("pipelineLaunchParamsVariableName") = "probe");
    const auto& options = nb::cast<const pyoptix::PipelineCompileOptions&>(probe);
    if (options.pipelineLaunchParamsVariableName != "probe" || options.options.numPayloadValues != 5) {
        throw nb::import_error("warp-optix requires the pyoptix 9.1.4 PipelineCompileOptions layout.");
    }
}

} // namespace

#include "clusters.h"
#include "spheres.h"

NB_MODULE(_ext, m) {
    m.doc() = "Additional OptiX bindings for the pyoptix dependency";
    m.def("optix_version", &optix_version, "OptiX SDK version used to compile this supplemental extension.");
    m.def("validate_pyoptix_bindings", &validate_pyoptix_bindings);
    m.def("add_missing_enum_values", &add_missing_enum_values);
    m.def("sync_module_options", &sync_module_options);
    bind_clusters(m);
    m.def("getCoopVecProperty", [](const pyoptix::DeviceContext& context) {
        ensure_optix_initialized();
        uint32_t flags = 0;
        PYOPTIX_CHECK(optixDeviceContextGetProperty(context.deviceContext, OPTIX_DEVICE_PROPERTY_COOP_VEC, &flags,
                                                    sizeof(flags)));
        return flags;
    });
    m.def("coopVecMatrixComputeSize", &warp_optix_ext::coopVecMatrixComputeSize, nb::arg("context"), nb::arg("N"),
          nb::arg("K"), nb::arg("elementType"), nb::arg("layout"), nb::arg("rowColumnStrideInBytes") = 0u);
    m.def("coopVecMatrixConvert", &warp_optix_ext::coopVecMatrixConvert, nb::arg("context"), nb::arg("stream"),
          nb::arg("inputLayers"), nb::arg("inputNetworks"), nb::arg("outputLayers"), nb::arg("outputNetworks"),
          nb::arg("inputNetworkStrideInBytes") = 0u, nb::arg("outputNetworkStrideInBytes") = 0u,
          nb::arg("numNetworks") = 1u);
    // PyOptiX 9.1.4 does not bind these temporal-denoiser fields.
    m.def("set_internal_guide_layers",
          [](OptixDenoiserGuideLayer& guides, const OptixImage2D& previousOutput, const OptixImage2D& output) {
              guides.previousOutputInternalGuideLayer = previousOutput;
              guides.outputInternalGuideLayer = output;
          });
    m.def("set_temporal_mode_use_previous_layers",
          [](OptixDenoiserParams& params, unsigned int value) { params.temporalModeUsePreviousLayers = value; });
    m.def("denoiser_temporal_sizes", [](const OptixDenoiserSizes& sizes) {
        return nb::make_tuple(sizes.computeAverageColorSizeInBytes, sizes.internalGuideLayerPixelSizeInBytes);
    });
    // Our private OptiX dispatch table is initialized lazily: importing the
    // package must also work on machines without an NVIDIA driver.
    nb::enum_<OptixDevicePropertyCoopVecFlags>(m, "DevicePropertyCoopVecFlags", nb::is_arithmetic())
        .value("DEVICE_PROPERTY_COOP_VEC_FLAG_NONE", OPTIX_DEVICE_PROPERTY_COOP_VEC_FLAG_NONE)
        .value("DEVICE_PROPERTY_COOP_VEC_FLAG_STANDARD", OPTIX_DEVICE_PROPERTY_COOP_VEC_FLAG_STANDARD)
        .export_values();

    nb::enum_<OptixCoopVecElemType>(m, "CoopVecElemType", nb::is_arithmetic())
        .value("COOP_VEC_ELEM_TYPE_UNKNOWN", OPTIX_COOP_VEC_ELEM_TYPE_UNKNOWN)
        .value("COOP_VEC_ELEM_TYPE_FLOAT16", OPTIX_COOP_VEC_ELEM_TYPE_FLOAT16)
        .value("COOP_VEC_ELEM_TYPE_FLOAT32", OPTIX_COOP_VEC_ELEM_TYPE_FLOAT32)
        .value("COOP_VEC_ELEM_TYPE_UINT8", OPTIX_COOP_VEC_ELEM_TYPE_UINT8)
        .value("COOP_VEC_ELEM_TYPE_INT8", OPTIX_COOP_VEC_ELEM_TYPE_INT8)
        .value("COOP_VEC_ELEM_TYPE_UINT32", OPTIX_COOP_VEC_ELEM_TYPE_UINT32)
        .value("COOP_VEC_ELEM_TYPE_INT32", OPTIX_COOP_VEC_ELEM_TYPE_INT32)
        .value("COOP_VEC_ELEM_TYPE_FLOAT8_E4M3", OPTIX_COOP_VEC_ELEM_TYPE_FLOAT8_E4M3)
        .value("COOP_VEC_ELEM_TYPE_FLOAT8_E5M2", OPTIX_COOP_VEC_ELEM_TYPE_FLOAT8_E5M2)
        .export_values();

    nb::enum_<OptixCoopVecMatrixLayout>(m, "CoopVecMatrixLayout", nb::is_arithmetic())
        .value("COOP_VEC_MATRIX_LAYOUT_ROW_MAJOR", OPTIX_COOP_VEC_MATRIX_LAYOUT_ROW_MAJOR)
        .value("COOP_VEC_MATRIX_LAYOUT_COLUMN_MAJOR", OPTIX_COOP_VEC_MATRIX_LAYOUT_COLUMN_MAJOR)
        .value("COOP_VEC_MATRIX_LAYOUT_INFERENCING_OPTIMAL", OPTIX_COOP_VEC_MATRIX_LAYOUT_INFERENCING_OPTIMAL)
        .value("COOP_VEC_MATRIX_LAYOUT_TRAINING_OPTIMAL", OPTIX_COOP_VEC_MATRIX_LAYOUT_TRAINING_OPTIMAL)
        .export_values();

    nb::class_<OptixCoopVecMatrixDescription>(m, "CoopVecMatrixDescription")
        .def(nb::init<>())
        .def_rw("N", &OptixCoopVecMatrixDescription::N)
        .def_rw("K", &OptixCoopVecMatrixDescription::K)
        .def_rw("offsetInBytes", &OptixCoopVecMatrixDescription::offsetInBytes)
        .def_rw("elementType", &OptixCoopVecMatrixDescription::elementType)
        .def_rw("layout", &OptixCoopVecMatrixDescription::layout)
        .def_rw("rowColumnStrideInBytes", &OptixCoopVecMatrixDescription::rowColumnStrideInBytes)
        .def_rw("sizeInBytes", &OptixCoopVecMatrixDescription::sizeInBytes);

    m.attr("PRIMITIVE_TYPE_ROUND_CATMULLROM") =
        nb::int_(static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM));
    m.attr("PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE") =
        nb::int_(static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE));
    m.attr("PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER") =
        nb::int_(static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER));
    m.attr("PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM") =
        nb::int_(static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM));
    m.attr("PRIMITIVE_TYPE_FLAGS_FLAT_QUADRATIC_BSPLINE") =
        nb::int_(static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_FLAT_QUADRATIC_BSPLINE));
    m.attr("PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER") =
        nb::int_(static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER));
    m.attr("PIXEL_FORMAT_FLOAT2") = nb::int_(static_cast<unsigned int>(OPTIX_PIXEL_FORMAT_FLOAT2));
    m.attr("PIXEL_FORMAT_INTERNAL_GUIDE_LAYER") =
        nb::int_(static_cast<unsigned int>(OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER));
    m.attr("DENOISER_MODEL_KIND_TEMPORAL") = nb::int_(static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_TEMPORAL));
    m.attr("DENOISER_MODEL_KIND_TEMPORAL_AOV") =
        nb::int_(static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV));
    m.attr("DENOISER_MODEL_KIND_UPSCALE2X") = nb::int_(static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_UPSCALE2X));
    m.attr("DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X") =
        nb::int_(static_cast<unsigned int>(OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X));
    bind_spheres(m);
}
