// Copyright (c) 2022 NVIDIA CORPORATION All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// PyOptiX 9.1.4 does not export native handles or a C API. These mirrors of
// its upstream wrapper definitions provide a deliberately version-pinned
// nanobind bridge. No PyOptiX types are registered by our extension: objects
// are only ever created by PyOptiX and accessed here by reference. Only the
// data layout and the sync() helpers used by this extension are mirrored. At
// import we verify the registered type identities, sizes, and a field layout
// before accessing them. Replace this bridge with upstream capsules when they
// become available.
namespace pyoptix {
struct DeviceContext {
    OptixDeviceContext deviceContext = 0;
    nb::object logCallbackFunction;
};

struct PipelineCompileOptions {
    std::string pipelineLaunchParamsVariableName;
    OptixPipelineCompileOptions options{};
};

struct ModuleCompileBoundValueEntry {
    void sync() {
        entry.annotation = annotation.c_str();
        entry.sizeInBytes = value.size();
        entry.boundValuePtr = value.data();
    }

    OptixModuleCompileBoundValueEntry entry{};
    std::string annotation;
    std::vector<std::byte> value;
};

struct PayloadType {
    void sync() {
        payload_type.numPayloadValues = static_cast<unsigned int>(payload_semantics.size());
        payload_type.payloadSemantics = payload_semantics.empty() ? nullptr : payload_semantics.data();
    }

    OptixPayloadType payload_type{};
    std::vector<uint32_t> payload_semantics;
};

struct ModuleCompileOptions {
    OptixModuleCompileOptions options{};
    std::vector<pyoptix::ModuleCompileBoundValueEntry> pyboundValues;
    std::vector<OptixModuleCompileBoundValueEntry> boundValues;
    std::vector<pyoptix::PayloadType> pypayloadTypes;
    std::vector<OptixPayloadType> payloadTypes;
};

} // namespace pyoptix
