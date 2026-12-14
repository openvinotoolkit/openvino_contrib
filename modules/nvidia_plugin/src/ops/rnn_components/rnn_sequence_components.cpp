// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rnn_sequence_components.hpp"

#include <cuda/constant_factory.hpp>
#include <ops/converters.hpp>
#include <kernels/permute_fallback.hpp>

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

TransposeTensorAdapterBase::TransposeTensorAdapterBase(cudaDataType_t element_type,
                                                       size_t element_size,
                                                       const std::vector<int64_t>& src_shape,
                                                       const std::vector<int64_t>& dst_shape,
                                                       const std::vector<int>& mode)
    : element_type_{element_type},
      element_size_{element_size},
      src_shape_{src_shape},
      dst_shape_{dst_shape},
      src_mode_(mode.size()),
      dst_mode_{mode} {
    std::iota(src_mode_.begin(), src_mode_.end(), 0);
    const auto num_elements = ov::shape_size(src_shape_);
    OPENVINO_ASSERT(num_elements > 0);
    OPENVINO_ASSERT(num_elements == ov::shape_size(dst_shape_));
    OPENVINO_ASSERT(src_shape_.size() == dst_shape_.size());
    OPENVINO_ASSERT(src_shape_.size() == src_mode_.size());
    OPENVINO_ASSERT(src_mode_.size() == dst_mode_.size());
    if (!isTypeSupported(element_type_)) {
        throw_ov_exception(
            fmt::format("TransposeTensorAdapterBase: unsupported argument type: {}", toString(element_type_)));
    }
}

void TransposeTensorAdapterBase::requestWorkbuffer(std::vector<size_t>& workbuffers_sizes) {
    workbuffer_.addRequest(workbuffers_sizes, ov::shape_size(src_shape_) * element_size_);
}

void* TransposeTensorAdapterBase::dnnApiPtr(const std::vector<Workbuffers::mutable_buffer>& mutable_buffers) const {
    return workbuffer_.requiredPtr(mutable_buffers);
}

void TransposeTensorAdapterBase::execute(const InferenceRequestContext& context, const void* src, void* dst) const {
#if defined(CUTENSOR_VERSION) && CUTENSOR_VERSION >= 20000
    OPENVINO_ASSERT(src_shape_.size() <= kernel::PermuteFallbackParams::kMaxRank);
    kernel::PermuteFallbackParams params{};
    params.rank = static_cast<int>(src_shape_.size());
    params.num_elements = ov::shape_size(src_shape_);
    for (size_t axis = 0; axis < src_shape_.size(); ++axis) {
        params.out_extents[axis] = dst_shape_[axis];
        params.out_strides[axis] = ov::row_major_stride(dst_shape_, axis);
        params.in_strides_permuted[axis] = ov::row_major_stride(src_shape_, dst_mode_[axis]);
    }
    kernel::permute_fallback(context.getThreadContext().stream().get(), params, element_size_, src, dst);
#else
    cutensorTensorDescriptor_t src_desc{}, dst_desc{};
    initCuTensorDescriptor(context.getThreadContext().cuTensorHandle(), src_shape_, src_desc);
    initCuTensorDescriptor(context.getThreadContext().cuTensorHandle(), dst_shape_, dst_desc);
    throwIfError(::cutensorPermutation(&context.getThreadContext().cuTensorHandle().get(),
                                       &CUDA::NumericConst<CUDA::constants::one>(element_type_),
                                       src,
                                       &src_desc,
                                       src_mode_.data(),
                                       dst,
                                       &dst_desc,
                                       dst_mode_.data(),
                                       element_type_,
                                       context.getThreadContext().stream().get()));
#endif
}

#if !defined(CUTENSOR_VERSION) || CUTENSOR_VERSION < 20000
void TransposeTensorAdapterBase::initCuTensorDescriptor(const CUDA::CuTensorHandle& handle,
                                                        const std::vector<int64_t>& shape,
                                                        cutensorTensorDescriptor_t& desc) const {
    std::vector<int64_t> strides;
    strides.reserve(shape.size());
    for (size_t i = 0; i < shape.size(); i++) strides.push_back(ov::row_major_stride(shape, i));
    throwIfError(::cutensorInitTensorDescriptor(
        &handle.get(), &desc, shape.size(), shape.data(), strides.data(), element_type_, CUTENSOR_OP_IDENTITY));
}
#endif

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
