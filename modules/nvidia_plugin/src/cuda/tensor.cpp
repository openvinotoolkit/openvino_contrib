// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "tensor.hpp"

#include <type_traits>
#include <vector>

#include "constant_factory.hpp"

namespace CUDA {

#if defined(CUTENSOR_VERSION) && CUTENSOR_VERSION >= 20000
namespace {

template <typename T, auto Destroy>
struct CuTensorDeleter {
    void operator()(T resource) const noexcept { logIfError(Destroy(resource)); }
};

template <typename T, auto Destroy>
using CuTensorResource = std::unique_ptr<std::remove_pointer_t<T>, CuTensorDeleter<T, Destroy>>;

template <typename T, auto Destroy, typename Create>
CuTensorResource<T, Destroy> make_resource(Create create) {
    T resource{};
    throwIfError(create(&resource));
    return CuTensorResource<T, Destroy>{resource};
}

struct TensorType {
    cutensorDataType_t type;
    std::uint32_t alignment;
};

TensorType tensor_type(cudaDataType_t type) {
    // Tensor memory can be a view into a larger allocation. Only require element alignment.
    switch (type) {
        case CUDA_R_16F:
            return {CUTENSOR_R_16F, 2};
        case CUDA_R_16BF:
            return {CUTENSOR_R_16BF, 2};
        case CUDA_R_32F:
            return {CUTENSOR_R_32F, 4};
        case CUDA_R_64F:
            return {CUTENSOR_R_64F, 8};
        default:
            ov::nvidia_gpu::throw_ov_exception("Unsupported cuTENSOR permutation element type");
    }
}

auto make_tensor_descriptor(cutensorHandle_t handle, TensorType type, CuTensorPermutation::Layout layout) {
    return make_resource<cutensorTensorDescriptor_t, cutensorDestroyTensorDescriptor>([&](auto* desc) {
        return cutensorCreateTensorDescriptor(handle,
                                              desc,
                                              static_cast<std::uint32_t>(layout.extents.size()),
                                              layout.extents.data(),
                                              layout.strides.data(),
                                              type.type,
                                              type.alignment);
    });
}

}  // namespace

class CuTensorPermutation::Impl {
public:
    Impl(const CuTensorHandle& handle, cudaDataType_t type, Layout src, Layout dst)
        : handle_{handle}, scalar_type_{type == CUDA_R_64F ? CUDA_R_64F : CUDA_R_32F} {
        const auto src_desc = make_tensor_descriptor(handle_.get(), tensor_type(type), src);
        const auto dst_desc = make_tensor_descriptor(handle_.get(), tensor_type(type), dst);
        const auto compute = scalar_type_ == CUDA_R_64F ? CUTENSOR_COMPUTE_DESC_64F : CUTENSOR_COMPUTE_DESC_32F;
        const auto operation =
            make_resource<cutensorOperationDescriptor_t, cutensorDestroyOperationDescriptor>([&](auto* desc) {
                return cutensorCreatePermutation(handle_.get(),
                                                 desc,
                                                 src_desc.get(),
                                                 src.modes.data(),
                                                 CUTENSOR_OP_IDENTITY,
                                                 dst_desc.get(),
                                                 dst.modes.data(),
                                                 compute);
            });
        const auto preference = make_resource<cutensorPlanPreference_t, cutensorDestroyPlanPreference>([&](auto* pref) {
            return cutensorCreatePlanPreference(handle_.get(), pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
        });
        plan_ = make_resource<cutensorPlan_t, cutensorDestroyPlan>(
            [&](auto* plan) { return cutensorCreatePlan(handle_.get(), plan, operation.get(), preference.get(), 0); });
    }

    void execute(const CuTensorHandle&, const void* src, void* dst, cudaStream_t stream) const {
        const auto& one = NumericConst<constants::one>(scalar_type_);
        throwIfError(cutensorPermute(handle_.get(), plan_.get(), &one, src, dst, stream));
    }

private:
    CuTensorHandle handle_;
    cudaDataType_t scalar_type_;
    CuTensorResource<cutensorPlan_t, cutensorDestroyPlan> plan_;
};
#else
class CuTensorPermutation::Impl {
public:
    Impl(const CuTensorHandle& handle, cudaDataType_t type, Layout src, Layout dst)
        : type_{type}, src_modes_{src.modes.begin(), src.modes.end()}, dst_modes_{dst.modes.begin(), dst.modes.end()} {
        const auto init = [&](auto& desc, Layout layout) {
            throwIfError(cutensorInitTensorDescriptor(&handle.get(),
                                                      &desc,
                                                      static_cast<std::uint32_t>(layout.extents.size()),
                                                      layout.extents.data(),
                                                      layout.strides.data(),
                                                      type,
                                                      CUTENSOR_OP_IDENTITY));
        };
        init(src_desc_, src);
        init(dst_desc_, dst);
    }

    void execute(const CuTensorHandle& handle, const void* src, void* dst, cudaStream_t stream) const {
        const auto& one = NumericConst<constants::one>(type_);
        throwIfError(cutensorPermutation(&handle.get(),
                                         &one,
                                         src,
                                         &src_desc_,
                                         src_modes_.data(),
                                         dst,
                                         &dst_desc_,
                                         dst_modes_.data(),
                                         type_,
                                         stream));
    }

private:
    cudaDataType_t type_;
    cutensorTensorDescriptor_t src_desc_{};
    cutensorTensorDescriptor_t dst_desc_{};
    std::vector<std::int32_t> src_modes_;
    std::vector<std::int32_t> dst_modes_;
};
#endif

CuTensorPermutation::CuTensorPermutation(const CuTensorHandle& handle, cudaDataType_t type, Layout src, Layout dst)
    : impl_{std::make_unique<Impl>(handle, type, src, dst)} {}

CuTensorPermutation::~CuTensorPermutation() = default;

void CuTensorPermutation::execute(const CuTensorHandle& handle, const void* src, void* dst, cudaStream_t stream) const {
    impl_->execute(handle, src, dst, stream);
}

}  // namespace CUDA
