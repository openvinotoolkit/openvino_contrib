// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cutensor.h>

#include <cstdint>
#include <memory>
#include <span>

#include "runtime.hpp"

inline void throwIfError(
    cutensorStatus_t err,
    const std::experimental::source_location& location = std::experimental::source_location::current()) {
    if (err != CUTENSOR_STATUS_SUCCESS) ov::nvidia_gpu::throw_ov_exception(cutensorGetErrorString(err), location);
}

inline void logIfError(
    cutensorStatus_t err,
    const std::experimental::source_location& location = std::experimental::source_location::current()) {
    if (err != CUTENSOR_STATUS_SUCCESS) ov::nvidia_gpu::logError(cutensorGetErrorString(err), location);
}

namespace CUDA {

class CuTensorHandle : public Handle<cutensorHandle_t> {
public:
#if defined(CUTENSOR_VERSION) && CUTENSOR_VERSION >= 20000
    CuTensorHandle() : Handle(cutensorCreate, cutensorDestroy) {}
#else
    CuTensorHandle() : Handle(cutensorInit, nullptr) {}
#endif
};

class CuTensorPermutation {
public:
    struct Layout {
        std::span<const std::int64_t> extents;
        std::span<const std::int64_t> strides;
        std::span<const std::int32_t> modes;
    };

    CuTensorPermutation(const CuTensorHandle& handle, cudaDataType_t type, Layout src, Layout dst);
    ~CuTensorPermutation();

    void execute(const CuTensorHandle& request_handle, const void* src, void* dst, cudaStream_t stream) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace CUDA
