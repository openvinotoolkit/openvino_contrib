// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <fmt/format.h>

#include <algorithm>
#include <cuda/float16.hpp>
#include <type_traits>

#include "cum_sum.hpp"
#include "details/type_validator.hpp"

namespace ov {
namespace nvidia_gpu {
namespace kernel {

namespace {

constexpr unsigned kWarpSize = 32;
constexpr unsigned kMaxScanThreads = 512;
constexpr unsigned kMaxScanWarps = kMaxScanThreads / kWarpSize;

// The reference computes every step in the output type: out[k] = T(out[k-1] + in[k]), rounding the
// running sum to T after each addition. ReferenceStep reproduces that rounding for the 16-bit float
// types (whose additions the reference performs in float).
template <typename T>
struct ReferenceStep {
    static __device__ T add(T sum, T value) { return static_cast<T>(sum + value); }
};

template <>
struct ReferenceStep<__half> {
    static __device__ __half add(__half sum, __half value) {
        // ov::float16 adds in float and rounds to nearest even, as __float2half does.
        return __float2half(__half2float(sum) + __half2float(value));
    }
};

#ifdef CUDA_HAS_BF16_TYPE
template <>
struct ReferenceStep<__nv_bfloat16> {
    static __device__ __nv_bfloat16 add(__nv_bfloat16 sum, __nv_bfloat16 value) {
        // ov::bfloat16 adds in float and rounds with (bits + ((bits & 0x10000) >> 1)) >> 16
        // (ROUND_MODE_TO_NEAREST_EVEN in bfloat16.hpp), which differs from the IEEE rounding of
        // __float2bfloat16 when the kept LSB is 0; reproduce it to match the reference bit for bit.
        const unsigned bits = __float_as_uint(__bfloat162float(sum) + __bfloat162float(value));
        __nv_bfloat16_raw rounded;
        rounded.x = static_cast<unsigned short>((bits + ((bits & 0x10000u) >> 1)) >> 16);
        return __nv_bfloat16{rounded};
    }
};
#endif

// One thread per (outer, inner) row walks the axis sequentially, rounding the running sum to T on
// every step exactly as the reference recurrence does. Consecutive threads handle consecutive inner
// positions, so the loads are coalesced when inner_size > 1.
template <typename T>
__global__ void cum_sum_sequential(const T* x,
                                   T* y,
                                   const std::size_t axis_size,
                                   const std::size_t inner_size,
                                   const std::size_t num_rows,
                                   const bool exclusive,
                                   const bool reverse) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= num_rows) {
        return;
    }
    const std::size_t outer = row / inner_size;
    const std::size_t inner = row % inner_size;
    const std::size_t base = outer * axis_size * inner_size + inner;

    T sum{};  // +0
    for (std::size_t step = 0; step < axis_size; ++step) {
        const std::size_t j = reverse ? (axis_size - 1 - step) : step;
        const std::size_t offset = base + j * inner_size;
        const T value = x[offset];
        if (exclusive) {
            y[offset] = sum;  // reference: out[first] = 0, out[k] = out[k-1] + in[k-1]
            sum = ReferenceStep<T>::add(sum, value);
        } else {
            // reference: out[first] = in[first] (copied, so -0.0 and NaN payloads survive)
            sum = (step == 0) ? value : ReferenceStep<T>::add(sum, value);
            y[offset] = sum;
        }
    }
}

// Type in which the parallel scan adds. Integers add as unsigned values of at least 32 bits, which
// wraps around exactly like the reference's additions in T (the result is cast back to T).
template <typename T, typename = void>
struct ScanType {
    using type = T;  // float, double
};
template <typename T>
struct ScanType<T, std::enable_if_t<std::is_integral_v<T> && (sizeof(T) <= 4)>> {
    using type = unsigned int;
};
template <typename T>
struct ScanType<T, std::enable_if_t<std::is_integral_v<T> && (sizeof(T) == 8)>> {
    using type = unsigned long long;
};

// Types the parallel scan handles (see CumSum::useBlockScan()).
template <typename T>
constexpr bool kBlockScanType = std::is_integral_v<T> || std::is_same_v<T, float> || std::is_same_v<T, double>;

template <typename S>
__device__ S warpInclusiveScan(S value, unsigned lane) {
    for (unsigned delta = 1; delta < kWarpSize; delta <<= 1) {
        const S other = __shfl_up_sync(0xffffffffu, value, delta);
        if (lane >= delta) {
            value += other;
        }
    }
    return value;
}

// One block per (outer, inner) row scans the axis in chunks of blockDim.x elements: a warp-shuffle
// scan inside each warp, a scan of the warp totals, and a carry from the previous chunks.
template <typename T>
__global__ void cum_sum_block_scan(const T* x,
                                   T* y,
                                   const std::size_t axis_size,
                                   const std::size_t inner_size,
                                   const bool exclusive,
                                   const bool reverse) {
    using S = typename ScanType<T>::type;
    __shared__ S warp_totals[kMaxScanWarps];

    const std::size_t row = blockIdx.x;
    const std::size_t outer = row / inner_size;
    const std::size_t inner = row % inner_size;
    const std::size_t base = outer * axis_size * inner_size + inner;
    const unsigned lane = threadIdx.x % kWarpSize;
    const unsigned warp = threadIdx.x / kWarpSize;
    const unsigned num_warps = blockDim.x / kWarpSize;

    S carry = 0;  // sum of all previous chunks
    for (std::size_t chunk = 0; chunk < axis_size; chunk += blockDim.x) {
        const std::size_t step = chunk + threadIdx.x;
        const bool active = step < axis_size;
        const std::size_t j = reverse ? (axis_size - 1 - step) : step;
        const std::size_t offset = base + j * inner_size;
        const S value = active ? static_cast<S>(x[offset]) : S{0};

        const S warp_inclusive = warpInclusiveScan(value, lane);
        if (lane == kWarpSize - 1) {
            warp_totals[warp] = warp_inclusive;
        }
        __syncthreads();
        if (warp == 0) {
            const S total = lane < num_warps ? warp_totals[lane] : S{0};
            const S scanned = warpInclusiveScan(total, lane);
            if (lane < num_warps) {
                warp_totals[lane] = scanned;
            }
        }
        __syncthreads();

        const S before_warp = warp > 0 ? warp_totals[warp - 1] : S{0};
        const S warp_exclusive_raw = __shfl_up_sync(0xffffffffu, warp_inclusive, 1);
        const S warp_exclusive = lane > 0 ? warp_exclusive_raw : S{0};
        if (active) {
            const S result = exclusive ? (carry + (before_warp + warp_exclusive))
                                       : (carry + (before_warp + warp_inclusive));
            y[offset] = static_cast<T>(result);
        }
        carry += warp_totals[num_warps - 1];
        __syncthreads();  // warp_totals is rewritten by the next chunk
    }
}

}  // namespace

CumSum::CumSum(Type_t data_type,
               std::size_t outer_size,
               std::size_t axis_size,
               std::size_t inner_size,
               bool exclusive,
               bool reverse,
               std::size_t max_threads_per_block,
               std::size_t max_resident_threads)
    : data_type_{data_type},
      outer_size_{outer_size},
      axis_size_{axis_size},
      inner_size_{inner_size},
      exclusive_{exclusive},
      reverse_{reverse},
      max_threads_per_block_{max_threads_per_block},
      max_resident_threads_{max_resident_threads} {
    TypeValidator<AllElementTypesSwitch>::check(data_type_);
}

void CumSum::operator()(cudaStream_t stream, const void* input, void* output) const {
    switch (data_type_) {
#ifdef CUDA_HAS_BF16_TYPE
        case Type_t::bf16:
            return call<__nv_bfloat16>(stream, input, output);
#endif
        case Type_t::f16:
            return call<__half>(stream, input, output);
        case Type_t::f32:
            return call<float>(stream, input, output);
        case Type_t::f64:
            return call<double>(stream, input, output);
        case Type_t::i8:
            return call<int8_t>(stream, input, output);
        case Type_t::i16:
            return call<int16_t>(stream, input, output);
        case Type_t::i32:
            return call<int32_t>(stream, input, output);
        case Type_t::i64:
            return call<int64_t>(stream, input, output);
        case Type_t::u8:
            return call<uint8_t>(stream, input, output);
        case Type_t::u16:
            return call<uint16_t>(stream, input, output);
        case Type_t::u32:
            return call<uint32_t>(stream, input, output);
        case Type_t::u64:
            return call<uint64_t>(stream, input, output);
        default:
            throw_ov_exception(fmt::format("Element type = {} is not supported by CumSum operation !!", data_type_));
    }
}

template <typename T>
bool CumSum::useBlockScan() const {
    // f16/bf16 must round the running sum to T after every addition to match the reference, which
    // only a sequential scan can do. For the other types a parallel scan pays off when the axis is
    // long and either
    // - it is contiguous (inner_size == 1): one thread per row would read rows axis_size apart, or
    // - it is strided but has so few rows that the coalesced per-row threads would leave most of the
    //   GPU idle (e.g. [4, 2048, 64] along axis 1). With more rows the block scan's strided loads lose:
    //   on an RTX 4070, [256, 64, 256] along axis 1 took 289 us with it and 30 us without it.
    // Integer results are exact; f32/f64 add in a different order than the sequential reference,
    // so they may differ in the last bits.
    if constexpr (!kBlockScanType<T>) {
        return false;
    } else {
        const std::size_t num_rows = outer_size_ * inner_size_;
        return axis_size_ >= kMinBlockScanAxis &&
               (inner_size_ == 1 || num_rows * kStridedRowsPerResidentThread <= max_resident_threads_);
    }
}

template <typename T>
void CumSum::call(cudaStream_t stream, const void* input, void* output) const {
    const std::size_t num_rows = outer_size_ * inner_size_;
    if (num_rows == 0 || axis_size_ == 0) {
        return;
    }
    const auto* x = static_cast<const T*>(input);
    auto* y = static_cast<T*>(output);
    if constexpr (kBlockScanType<T>) {
        if (useBlockScan<T>()) {
            const std::size_t max_threads = std::min<std::size_t>(max_threads_per_block_, kMaxScanThreads);
            const std::size_t wanted = (axis_size_ + kWarpSize - 1) / kWarpSize * kWarpSize;
            const auto threads = static_cast<unsigned>(std::min(wanted, max_threads / kWarpSize * kWarpSize));
            cum_sum_block_scan<T><<<static_cast<unsigned>(num_rows), threads, 0, stream>>>(
                x, y, axis_size_, inner_size_, exclusive_, reverse_);
            throwIfError(cudaPeekAtLastError());
            return;
        }
    }
    const std::size_t threads = std::min(num_rows, max_threads_per_block_);
    const std::size_t blocks = (num_rows + threads - 1) / threads;
    cum_sum_sequential<T><<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(
        x, y, axis_size_, inner_size_, num_rows, exclusive_, reverse_);
    throwIfError(cudaPeekAtLastError());
}

}  // namespace kernel
}  // namespace nvidia_gpu
}  // namespace ov
