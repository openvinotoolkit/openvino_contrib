// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Out-of-range runtime indices of GatherElements, GatherND and ScatterElementsUpdate: like Gather
// (zero) and ScatterUpdate (skip), the kernels must never read or write outside their buffers.
// Every device buffer is surrounded by guard elements holding kGuard; a read outside the data
// buffer would return kGuard, and a write outside the output buffer would overwrite a guard.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include <cuda/runtime.hpp>
#include <kernels/gather_elements.hpp>
#include <kernels/gather_nd.hpp>
#include <kernels/scatter_elements_update.hpp>

using namespace ov::nvidia_gpu;

namespace {

constexpr int32_t kGuard = 777;
constexpr size_t kGuardSize = 64;
// The legacy default stream: kernels launched on it finish before the blocking cudaMemcpy of download().
const cudaStream_t kLegacyDefaultStream = nullptr;

// The kernels report launch errors with cudaPeekAtLastError(), which also returns an error an
// earlier test left behind; clear it before launching.
void clearStaleCudaError() { (void)cudaGetLastError(); }

// A device copy of `values` with kGuardSize guard elements on both sides.
template <typename T>
class GuardedBuffer {
public:
    explicit GuardedBuffer(const std::vector<T>& values)
        : size_{values.size()},
          allocation_{CUDA::DefaultStream::stream().malloc((size_ + 2 * kGuardSize) * sizeof(T))} {
        std::vector<T> host(size_ + 2 * kGuardSize, static_cast<T>(kGuard));
        std::copy(values.begin(), values.end(), host.begin() + kGuardSize);
        CUDA::DefaultStream::stream().upload(allocation_, host.data(), host.size() * sizeof(T));
    }

    void* get() const { return static_cast<T*>(allocation_.get()) + kGuardSize; }

    /// The buffer's elements; fails the test if a guard element was overwritten.
    std::vector<T> download() const {
        std::vector<T> host(size_ + 2 * kGuardSize);
        CUDA::DefaultStream::stream().download(host.data(), allocation_, host.size() * sizeof(T));
        for (size_t i = 0; i < kGuardSize; ++i) {
            EXPECT_EQ(host[i], static_cast<T>(kGuard)) << "write before the buffer at -" << (kGuardSize - i);
            EXPECT_EQ(host[kGuardSize + size_ + i], static_cast<T>(kGuard)) << "write past the buffer at +" << i;
        }
        return {host.begin() + kGuardSize, host.begin() + kGuardSize + size_};
    }

private:
    size_t size_;
    CUDA::DefaultAllocation allocation_;
};

template <typename Idx>
std::vector<int32_t> gatherElements2D(const std::vector<int32_t>& data,
                                      size_t data_cols,
                                      const std::vector<Idx>& indices,
                                      size_t indices_cols,
                                      int axis) {
    const size_t rows = data.size() / data_cols;
    kernel::GatherElementsParams params{};
    params.rank = 2;
    params.axis = axis;
    params.num_output_elements = indices.size();
    params.data_axis_dim = static_cast<long long>(axis == 0 ? rows : data_cols);
    params.indices_strides[0] = indices_cols;
    params.indices_strides[1] = 1;
    params.data_strides[0] = data_cols;
    params.data_strides[1] = 1;
    GuardedBuffer<int32_t> d_data{data};
    GuardedBuffer<Idx> d_indices{indices};
    GuardedBuffer<int32_t> d_output{std::vector<int32_t>(indices.size(), -1)};
    clearStaleCudaError();
    kernel::gather_elements(kLegacyDefaultStream,
                            params,
                            sizeof(int32_t),
                            sizeof(Idx),
                            d_data.get(),
                            d_indices.get(),
                            d_output.get());
    return d_output.download();
}

struct GatherNDCase {
    size_t batch_size;
    size_t num_index_tuples;
    size_t slice_size;
    size_t batch_block_size;
    std::vector<size_t> indexed_stride;
    std::vector<long long> indexed_dim;
};

template <typename Idx>
std::vector<int32_t> gatherND(const std::vector<int32_t>& data, const std::vector<Idx>& indices, const GatherNDCase& c) {
    kernel::GatherNDParams params{};
    params.batch_size = c.batch_size;
    params.num_index_tuples = c.num_index_tuples;
    params.slice_size = c.slice_size;
    params.batch_block_size = c.batch_block_size;
    params.index_len = static_cast<int>(c.indexed_dim.size());
    params.num_output_elements = c.batch_size * c.num_index_tuples * c.slice_size;
    for (size_t l = 0; l < c.indexed_dim.size(); ++l) {
        params.indexed_stride[l] = c.indexed_stride[l];
        params.indexed_dim[l] = c.indexed_dim[l];
    }
    GuardedBuffer<int32_t> d_data{data};
    GuardedBuffer<Idx> d_indices{indices};
    GuardedBuffer<int32_t> d_output{std::vector<int32_t>(params.num_output_elements, -1)};
    clearStaleCudaError();
    kernel::gather_nd(kLegacyDefaultStream,
                      params,
                      sizeof(int32_t),
                      sizeof(Idx),
                      d_data.get(),
                      d_indices.get(),
                      d_output.get());
    return d_output.download();
}

// ScatterElementsUpdate over a 2-D data [rows, cols] with indices/updates [rows, k] along axis 1.
template <typename Idx>
std::vector<int32_t> scatterElementsAxis1(const std::vector<int32_t>& data,
                                          size_t cols,
                                          const std::vector<Idx>& indices,
                                          const std::vector<int32_t>& updates,
                                          size_t k) {
    const size_t rows = data.size() / cols;
    kernel::ScatterElementsUpdateParams params{};
    params.rank = 2;
    params.axis = 1;
    params.num_rows = rows;
    params.updates_axis_size = k;
    params.data_axis_dim = static_cast<long long>(cols);
    params.num_data_elements = data.size();
    params.updates_shape[0] = rows;
    params.updates_shape[1] = k;
    params.updates_strides[0] = k;
    params.updates_strides[1] = 1;
    params.data_strides[0] = cols;
    params.data_strides[1] = 1;
    GuardedBuffer<int32_t> d_data{data};
    GuardedBuffer<Idx> d_indices{indices};
    GuardedBuffer<int32_t> d_updates{updates};
    GuardedBuffer<int32_t> d_output{std::vector<int32_t>(data.size(), -1)};
    clearStaleCudaError();
    kernel::scatter_elements_update(kLegacyDefaultStream,
                                    params,
                                    sizeof(int32_t),
                                    sizeof(Idx),
                                    d_data.get(),
                                    d_indices.get(),
                                    d_updates.get(),
                                    d_output.get());
    return d_output.download();
}

}  // namespace

TEST(GatherElementsKernelTest, OutOfRangeIndicesYieldZero) {
    const std::vector<int32_t> data{0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23};  // [3, 4]
    // axis 1, extent 4: 4 and -5 are out of range, -1 wraps to 3.
    const std::vector<int32_t> indices{0, 4, -5, -1, 3, std::numeric_limits<int32_t>::max()};  // [3, 2]
    const std::vector<int32_t> expected{0, 0, 0, 13, 23, 0};
    EXPECT_EQ(gatherElements2D(data, 4, indices, 2, 1), expected);
}

TEST(GatherElementsKernelTest, OutOfRangeI64IndicesYieldZero) {
    const std::vector<int32_t> data{0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23};  // [3, 4]
    // axis 0, extent 3.
    const std::vector<int64_t> indices{-3, 3, std::numeric_limits<int64_t>::min(), 2, -4, std::numeric_limits<int64_t>::max(), 1, -1};  // [2, 4]
    const std::vector<int32_t> expected{0, 0, 0, 23, 0, 0, 12, 23};
    EXPECT_EQ(gatherElements2D(data, 4, indices, 4, 0), expected);
}

TEST(GatherNDKernelTest, OutOfRangeIndexYieldsZeroSlice) {
    const std::vector<int32_t> data{0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32};  // [4, 3]
    // indices [3, 1]: whole rows; 4 and -5 are out of range for extent 4, -1 wraps to 3.
    const std::vector<int32_t> indices{4, -5, -1};
    const GatherNDCase c{1, 3, 3, 12, {3}, {4}};
    const std::vector<int32_t> expected{0, 0, 0, 0, 0, 0, 30, 31, 32};
    EXPECT_EQ(gatherND(data, indices, c), expected);
}

TEST(GatherNDKernelTest, OutOfRangeInnerComponentYieldsZero) {
    const std::vector<int32_t> data{0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32};  // [4, 3]
    // indices [3, 2]: (1, 3) has the 2nd component out of range for extent 3 (it would read 20).
    const std::vector<int64_t> indices{1, 3, -1, -1, 2, -4};
    const GatherNDCase c{1, 3, 1, 12, {3, 1}, {4, 3}};
    const std::vector<int32_t> expected{0, 32, 0};
    EXPECT_EQ(gatherND(data, indices, c), expected);
}

TEST(GatherNDKernelTest, OutOfRangeIndexDoesNotReadAnotherBatch) {
    // data [2, 3, 4], batch_dims 1, indices [2, 1]: batch 0 index 3 would read batch 1's row 0.
    std::vector<int32_t> data(24);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<int32_t>(100 + i);
    const std::vector<int32_t> indices{3, 0};
    const GatherNDCase c{2, 1, 4, 12, {4}, {3}};
    const std::vector<int32_t> expected{0, 0, 0, 0, 112, 113, 114, 115};
    EXPECT_EQ(gatherND(data, indices, c), expected);
}

TEST(ScatterElementsUpdateKernelTest, OutOfRangeIndicesAreSkipped) {
    const std::vector<int32_t> data{10, 20, 30, 40};  // [1, 4]
    // 4 and -5 are out of range for extent 4; -1 wraps to 3.
    const std::vector<int32_t> indices{1, 4, -5, -1};
    const std::vector<int32_t> updates{100, 400, 500, 900};
    const std::vector<int32_t> expected{10, 100, 30, 900};
    EXPECT_EQ(scatterElementsAxis1(data, 4, indices, updates, 4), expected);
}

TEST(ScatterElementsUpdateKernelTest, OutOfRangeIndicesDoNotWriteIntoOtherRows) {
    const std::vector<int32_t> data{1, 2, 3, 4, 5, 6};  // [2, 3]
    // Row 0: 3 would write into row 1; row 1: -4 would write into row 0 and INT64_MAX far away.
    const std::vector<int64_t> indices{3, 0, -4, 2, std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()};  // [2, 3]
    const std::vector<int32_t> updates{70, 80, 90, 91, 92, 93};
    const std::vector<int32_t> expected{80, 2, 3, 4, 5, 91};
    EXPECT_EQ(scatterElementsAxis1(data, 3, indices, updates, 3), expected);
}
