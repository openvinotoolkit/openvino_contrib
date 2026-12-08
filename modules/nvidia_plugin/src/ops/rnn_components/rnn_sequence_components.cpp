// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rnn_sequence_components.hpp"

#include <numeric>
#include <ops/converters.hpp>

namespace ov::nvidia_gpu::RNN::Details {

bool isRNNSequenceCudaGraphCompatible(const CUDA::Device& device) {
    const auto computeCompatabilityVersion = 10 * device.props().major + device.props().minor;
    const auto isDeviceSupported = computeCompatabilityVersion > 61;

    const auto cudnnVersion = ::cudnnGetVersion();
    const auto isCudnnSupported = cudnnVersion != 8500 && cudnnVersion != 8600;

    return isDeviceSupported || isCudnnSupported;
}

inline bool isTypeSupported(cudaDataType_t type) {
    switch (type) {
        case CUDA_R_16F:
        case CUDA_R_32F:
        case CUDA_R_16BF:
        case CUDA_R_64F:
            return true;
        default:
            return false;
    }
}

TransposeTensorAdapterBase::TransposeTensorAdapterBase(const CUDA::CuTensorHandle& handle,
                                                       cudaDataType_t element_type,
                                                       size_t element_size,
                                                       const std::vector<int64_t>& src_shape,
                                                       const std::vector<int64_t>& dst_shape,
                                                       const std::vector<int>& mode)
    : size_bytes_{ov::shape_size(src_shape) * element_size} {
    const auto num_elements = ov::shape_size(src_shape);
    OPENVINO_ASSERT(num_elements > 0);
    OPENVINO_ASSERT(num_elements == ov::shape_size(dst_shape));
    OPENVINO_ASSERT(src_shape.size() == dst_shape.size());
    OPENVINO_ASSERT(src_shape.size() == mode.size());
    if (!isTypeSupported(element_type)) {
        throw_ov_exception(
            fmt::format("TransposeTensorAdapterBase: unsupported argument type: {}", toString(element_type)));
    }

    const auto row_major_strides = [](const std::vector<int64_t>& shape) {
        std::vector<int64_t> strides;
        strides.reserve(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) strides.push_back(ov::row_major_stride(shape, i));
        return strides;
    };
    std::vector<int> src_mode(mode.size());
    std::iota(src_mode.begin(), src_mode.end(), 0);
    const auto src_strides = row_major_strides(src_shape);
    const auto dst_strides = row_major_strides(dst_shape);
    using Layout = CUDA::CuTensorPermutation::Layout;
    permutation_.emplace(
        handle, element_type, Layout{src_shape, src_strides, src_mode}, Layout{dst_shape, dst_strides, mode});
}

void TransposeTensorAdapterBase::requestWorkbuffer(std::vector<size_t>& workbuffers_sizes) {
    workbuffer_.addRequest(workbuffers_sizes, size_bytes_);
}

void* TransposeTensorAdapterBase::dnnApiPtr(const std::vector<Workbuffers::mutable_buffer>& mutable_buffers) const {
    return workbuffer_.requiredPtr(mutable_buffers);
}

void TransposeTensorAdapterBase::execute(const InferenceRequestContext& context, const void* src, void* dst) const {
    const auto& thread_context = context.getThreadContext();
    permutation_->execute(thread_context.cuTensorHandle(), src, dst, thread_context.stream().get());
}

void TransposeInputTensorAdapter::execute(const InferenceRequestContext& context,
                                          CUDA::DevicePointer<const void*> input,
                                          const std::vector<Workbuffers::mutable_buffer>& dst) const {
    TransposeTensorAdapterBase::execute(context, input.get(), workbuffer_.requiredPtr(dst));
}

void TransposeOutputTensorAdapter::execute(const InferenceRequestContext& context,
                                           const std::vector<Workbuffers::mutable_buffer>& src,
                                           CUDA::DevicePointer<void*> output) const {
    TransposeTensorAdapterBase::execute(context, workbuffer_.requiredPtr(src), output.get());
}

}  // namespace ov::nvidia_gpu::RNN::Details
