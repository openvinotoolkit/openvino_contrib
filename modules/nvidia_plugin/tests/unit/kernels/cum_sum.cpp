// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// CumSum against the OpenVINO reference recurrence: out[first] = exclusive ? 0 : in[first],
// out[k] = out[k-1] + in[k (or k-1 when exclusive)], computed in the output type.
// f16/bf16 and integers must match bit for bit, on both the sequential and the block-scan path.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <cuda/runtime.hpp>
#include <kernels/cum_sum.hpp>
#include <openvino/core/type/bfloat16.hpp>
#include <openvino/core/type/float16.hpp>

using namespace ov::nvidia_gpu;

namespace {

struct Layout {
    size_t outer;
    size_t axis;
    size_t inner;
    size_t size() const { return outer * axis * inner; }
};

// The reference recurrence (core/reference/include/openvino/reference/cum_sum.hpp) on [outer, axis, inner].
template <typename T>
std::vector<T> referenceCumSum(const std::vector<T>& in, const Layout& l, bool exclusive, bool reverse) {
    std::vector<T> out(in.size());
    for (size_t o = 0; o < l.outer; ++o) {
        for (size_t i = 0; i < l.inner; ++i) {
            auto at = [&l, o, i, reverse](size_t step) {
                const size_t j = reverse ? l.axis - 1 - step : step;
                return (o * l.axis + j) * l.inner + i;
            };
            out[at(0)] = exclusive ? T{0} : in[at(0)];
            for (size_t step = 1; step < l.axis; ++step) {
                out[at(step)] = out[at(step - 1)] + in[exclusive ? at(step - 1) : at(step)];
            }
        }
    }
    return out;
}

template <typename T>
std::vector<T> runCumSum(kernel::Type_t type,
                         const std::vector<T>& in,
                         const Layout& l,
                         bool exclusive,
                         bool reverse,
                         size_t max_resident_threads) {
    kernel::CumSum cum_sum{type, l.outer, l.axis, l.inner, exclusive, reverse, 1024, max_resident_threads};
    const auto& stream = CUDA::DefaultStream::stream();
    const size_t bytes = in.size() * sizeof(T);
    auto d_in = stream.malloc(bytes);
    auto d_out = stream.malloc(bytes);
    stream.upload(d_in, in.data(), bytes);
    (void)cudaGetLastError();  // the kernel's cudaPeekAtLastError() would report an error left by an earlier test
    cum_sum(nullptr, d_in.get(), d_out.get());  // legacy default stream: done before the blocking download
    std::vector<T> out(in.size());
    stream.download(out.data(), d_out, bytes);
    return out;
}

template <typename T>
void expectBitwiseEqual(const std::vector<T>& actual, const std::vector<T>& expected, const char* what) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t k = 0; k < actual.size(); ++k) {
        ASSERT_EQ(0, std::memcmp(&actual[k], &expected[k], sizeof(T)))
            << what << ": element " << k << " is " << static_cast<double>(actual[k]) << ", reference "
            << static_cast<double>(expected[k]);
    }
}

// Rows needed to fill the GPU: 0 keeps strided axes (inner > 1) on the sequential path, a huge
// value sends every axis of at least kMinBlockScanAxis elements to the block scan.
constexpr size_t kSequentialWhenStrided = 0;
constexpr size_t kAlwaysBlockScan = size_t{1} << 40;

template <typename T>
void checkAllModes(kernel::Type_t type, const std::vector<T>& in, const Layout& l, size_t max_resident_threads) {
    for (const bool exclusive : {false, true}) {
        for (const bool reverse : {false, true}) {
            SCOPED_TRACE(testing::Message() << "outer=" << l.outer << " axis=" << l.axis << " inner=" << l.inner
                                            << " exclusive=" << exclusive << " reverse=" << reverse
                                            << " max_resident_threads=" << max_resident_threads);
            expectBitwiseEqual(runCumSum(type, in, l, exclusive, reverse, max_resident_threads),
                               referenceCumSum(in, l, exclusive, reverse),
                               "cumsum");
        }
    }
}

template <typename T>
std::vector<T> randomValues(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 gen{seed};
    std::uniform_real_distribution<float> dist{lo, hi};
    std::vector<T> v(n);
    for (auto& x : v) x = static_cast<T>(dist(gen));
    return v;
}

template <typename T>
std::vector<T> randomIntegers(size_t n, int64_t lo, int64_t hi, unsigned seed) {
    std::mt19937_64 gen{seed};
    std::uniform_int_distribution<int64_t> dist{lo, hi};
    std::vector<T> v(n);
    for (auto& x : v) x = static_cast<T>(dist(gen));
    return v;
}

}  // namespace

// Reviewer's example: in f16, 2048 + 1 rounds back to 2048 at every step.
TEST(CumSumKernelTest, F16RoundsTheRunningSumEveryStep) {
    const std::vector<ov::float16> in{ov::float16{2048.f}, ov::float16{1.f}, ov::float16{1.f}};
    const auto out = runCumSum(kernel::Type_t::f16, in, Layout{1, 3, 1}, false, false, kSequentialWhenStrided);
    EXPECT_EQ(static_cast<float>(out[2]), 2048.f);
    checkAllModes(kernel::Type_t::f16, in, Layout{1, 3, 1}, kSequentialWhenStrided);
}

TEST(CumSumKernelTest, F16LongAxisOfOnesSaturatesLikeTheReference) {
    const std::vector<ov::float16> in(4096, ov::float16{1.f});
    checkAllModes(kernel::Type_t::f16, in, Layout{1, 4096, 1}, kAlwaysBlockScan);  // f16 never uses the block scan
}

TEST(CumSumKernelTest, F16RandomMatchesTheReference) {
    checkAllModes(kernel::Type_t::f16, randomValues<ov::float16>(3 * 1500 * 2, -10.f, 30.f, 1), Layout{3, 1500, 2},
                  kSequentialWhenStrided);
}

#ifdef CUDA_HAS_BF16_TYPE
TEST(CumSumKernelTest, Bf16RandomMatchesTheReference) {
    checkAllModes(kernel::Type_t::bf16, randomValues<ov::bfloat16>(2 * 700 * 3, -1.f, 3.f, 2), Layout{2, 700, 3},
                  kSequentialWhenStrided);
    // An f32 partial sum whose kept bf16 LSB is 0 and remainder > 0x8000: ov::bfloat16 rounds it down.
    checkAllModes(kernel::Type_t::bf16, std::vector<ov::bfloat16>{ov::bfloat16{1.f}, ov::bfloat16{0.005859375f}},
                  Layout{1, 2, 1}, kSequentialWhenStrided);
}
#endif

TEST(CumSumKernelTest, InclusiveFirstElementIsCopied) {
    const std::vector<ov::float16> in{ov::float16{-0.f}, ov::float16{1.f}};
    const auto out = runCumSum(kernel::Type_t::f16, in, Layout{1, 2, 1}, false, false, kSequentialWhenStrided);
    EXPECT_TRUE(std::signbit(static_cast<float>(out[0])));
}

TEST(CumSumKernelTest, I32BlockScanMatchesTheReference) {
    // Contiguous axis longer than one 512-thread chunk, not a multiple of the warp size.
    checkAllModes(kernel::Type_t::i32, randomIntegers<int32_t>(2 * 5000, -1000, 1000, 3), Layout{2, 5000, 1},
                  kSequentialWhenStrided);
    // Strided axis with too few rows to fill the GPU.
    checkAllModes(kernel::Type_t::i32, randomIntegers<int32_t>(1 * 1300 * 3, -1000, 1000, 4), Layout{1, 1300, 3},
                  kAlwaysBlockScan);
    // The attention_mask.cumsum(-1) shape of a long prompt.
    checkAllModes(kernel::Type_t::i32, std::vector<int32_t>(32768, 1), Layout{1, 32768, 1}, kSequentialWhenStrided);
}

TEST(CumSumKernelTest, I32SequentialMatchesTheReference) {
    checkAllModes(kernel::Type_t::i32, randomIntegers<int32_t>(5 * 300 * 7, -1000, 1000, 5), Layout{5, 300, 7},
                  kSequentialWhenStrided);
    checkAllModes(kernel::Type_t::i32, randomIntegers<int32_t>(9 * 40, -1000, 1000, 6), Layout{9, 40, 1},
                  kAlwaysBlockScan);  // axis below kMinBlockScanAxis
}

TEST(CumSumKernelTest, IntegersWrapAroundLikeTheReference) {
    checkAllModes(kernel::Type_t::i8, randomIntegers<int8_t>(3 * 1000, -128, 127, 7), Layout{3, 1000, 1},
                  kSequentialWhenStrided);
    checkAllModes(kernel::Type_t::u8, randomIntegers<uint8_t>(1000 * 2, 0, 255, 8), Layout{1, 1000, 2},
                  kAlwaysBlockScan);
    checkAllModes(kernel::Type_t::i16, randomIntegers<int16_t>(2000, -32768, 32767, 9), Layout{1, 2000, 1},
                  kSequentialWhenStrided);
    checkAllModes(kernel::Type_t::i64,
                  randomIntegers<int64_t>(3000, std::numeric_limits<int64_t>::min() / 2,
                                          std::numeric_limits<int64_t>::max() / 2, 10),
                  Layout{1, 3000, 1}, kSequentialWhenStrided);
    checkAllModes(kernel::Type_t::u64, randomIntegers<uint64_t>(700, 0, std::numeric_limits<int64_t>::max(), 11),
                  Layout{1, 700, 1}, kSequentialWhenStrided);
}

// f32 on the block scan adds in a different order than the sequential reference: compare with a
// tolerance relative to the magnitude of the partial sums.
TEST(CumSumKernelTest, F32BlockScanIsCloseToTheReference) {
    const Layout l{2, 3000, 1};
    const auto in = randomValues<float>(l.size(), -1.f, 1.f, 12);
    for (const bool exclusive : {false, true}) {
        for (const bool reverse : {false, true}) {
            const auto out = runCumSum(kernel::Type_t::f32, in, l, exclusive, reverse, kSequentialWhenStrided);
            std::vector<double> exact(in.begin(), in.end());
            const auto expected = referenceCumSum(exact, l, exclusive, reverse);
            for (size_t k = 0; k < out.size(); ++k) {
                ASSERT_NEAR(out[k], expected[k], 1e-4) << "element " << k << " exclusive=" << exclusive
                                                       << " reverse=" << reverse;
            }
        }
    }
}
