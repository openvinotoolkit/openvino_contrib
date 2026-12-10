// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "details/cuda_type_traits.hpp"
#include "details/error.hpp"

namespace ov {
namespace nvidia_gpu {
namespace kernel {

/**
 * @brief CUDA kernel wrapper for opset3 CumSum.
 *
 * The tensor is viewed as [outer, axis, inner]. `exclusive` writes the running sum before adding
 * the current element; `reverse` scans the axis from the end.
 *
 * - f16/bf16: one thread per (outer, inner) row scans the axis sequentially and rounds the running
 *   sum to the output type after every addition, matching the reference recurrence bit for bit.
 * - integers, f32, f64: when the axis is long and either contiguous or strided over few rows, one
 *   block per row scans the axis in parallel. Integers wrap around like the
 *   reference; f32/f64 add in a different order than the sequential reference. Otherwise the
 *   sequential per-row scan is used.
 */
class CumSum {
public:
    /// Shortest axis worth a block-wide parallel scan.
    static constexpr std::size_t kMinBlockScanAxis = 64;
    /// A strided axis (inner_size > 1) uses the block scan only while num_rows * this factor is at
    /// most the number of threads the GPU runs at once.
    static constexpr std::size_t kStridedRowsPerResidentThread = 64;

    CumSum(Type_t data_type,
           std::size_t outer_size,
           std::size_t axis_size,
           std::size_t inner_size,
           bool exclusive,
           bool reverse,
           std::size_t max_threads_per_block,
           std::size_t max_resident_threads);

    void operator()(cudaStream_t stream, const void* input, void* output) const;

    template <typename T>
    void call(cudaStream_t stream, const void* input, void* output) const;

private:
    template <typename T>
    bool useBlockScan() const;

    Type_t data_type_;
    std::size_t outer_size_;
    std::size_t axis_size_;
    std::size_t inner_size_;
    bool exclusive_;
    bool reverse_;
    std::size_t max_threads_per_block_;
    std::size_t max_resident_threads_;  // threads the GPU runs at once: rows needed to fill it
};

}  // namespace kernel
}  // namespace nvidia_gpu
}  // namespace ov
