// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <vector>

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "openvino/op/constant.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

#include "cuda_test_constants.hpp"

namespace {
using namespace ov::test;
using namespace ov::test::utils;

// precision, data shape, axis, exclusive, reverse
using CumSumParams = std::tuple<ov::element::Type, ov::Shape, std::int64_t, bool, bool>;

class CumSumNVIDIATest : public ov::test::SubgraphBaseTest, public testing::WithParamInterface<CumSumParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CumSumParams>& obj) {
        const auto& [precision, data_shape, axis, exclusive, reverse] = obj.param;
        std::ostringstream result;
        result << "prec=" << precision << "_shape=" << ov::test::utils::vec2str(data_shape) << "_axis=" << axis
               << "_excl=" << exclusive << "_rev=" << reverse;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = DEVICE_NVIDIA;
        const auto& [precision, data_shape, axis, exclusive, reverse] = GetParam();
        abs_threshold = (precision == ov::element::f16) ? 5e-2 : 2e-3;
        if (precision == ov::element::f32 && ov::shape_size(data_shape) > 1000) {
            // Long f32 axes take the parallel scan, which adds in a different order than the reference.
            rel_threshold = 1e-5;
        }

        init_input_shapes(ov::test::static_shapes_to_test_representation(std::vector<ov::Shape>{data_shape}));
        auto data = std::make_shared<ov::op::v0::Parameter>(precision, inputDynamicShapes[0]);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
        auto cum_sum = std::make_shared<ov::op::v0::CumSum>(data, axis_const, exclusive, reverse);
        auto result = std::make_shared<ov::op::v0::Result>(cum_sum);
        function = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{data}, "CumSum");
    }
};

TEST_P(CumSumNVIDIATest, Inference) {
    run();
}

// All-ones input over long axes: exact integer prefix sums on the parallel scan. (The f16 rounding of
// the reference recurrence is checked on the kernel itself in unit/kernels/cum_sum.cpp, because the
// plugin may run an f16 model in f32.)
class CumSumOnesNVIDIATest : public CumSumNVIDIATest {
protected:
    void SetUp() override {
        CumSumNVIDIATest::SetUp();
        abs_threshold = 0;
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        const auto& fi = funcInputs[0];
        ov::Tensor t{fi.get_element_type(), targetInputStaticShapes[0]};
        const size_t n = ov::shape_size(targetInputStaticShapes[0]);
        auto* p = t.data<std::int32_t>();
        std::fill(p, p + n, 1);
        inputs.insert({fi.get_node_shared_ptr(), t});
    }
};

TEST_P(CumSumOnesNVIDIATest, Inference) {
    run();
}

const std::vector<ov::element::Type> precisions = {ov::element::f32, ov::element::f16, ov::element::i32};

INSTANTIATE_TEST_SUITE_P(smoke_CumSum,
                         CumSumNVIDIATest,
                         ::testing::Combine(::testing::ValuesIn(precisions),
                                            ::testing::ValuesIn(std::vector<ov::Shape>{{8}, {4, 5}, {2, 3, 4}}),
                                            ::testing::Values(std::int64_t{-1}),
                                            ::testing::Values(false, true),   // exclusive
                                            ::testing::Values(false, true)),  // reverse
                         CumSumNVIDIATest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_CumSum_axis,
                         CumSumNVIDIATest,
                         ::testing::Values(CumSumParams{ov::element::f32, ov::Shape{3, 5, 7}, 0, false, false},
                                           CumSumParams{ov::element::f32, ov::Shape{3, 5, 7}, 1, true, false},
                                           CumSumParams{ov::element::i32, ov::Shape{4, 6}, 0, false, true}),
                         CumSumNVIDIATest::getTestCaseName);

// Axes long enough for the parallel scan: contiguous, and strided with few rows.
INSTANTIATE_TEST_SUITE_P(smoke_CumSum_long_axis,
                         CumSumNVIDIATest,
                         ::testing::Combine(::testing::Values(ov::element::f32, ov::element::i32),
                                            ::testing::ValuesIn(std::vector<ov::Shape>{{2, 3000}, {1, 1300, 3}}),
                                            ::testing::Values(std::int64_t{1}),
                                            ::testing::Values(false, true),   // exclusive
                                            ::testing::Values(false, true)),  // reverse
                         CumSumNVIDIATest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_CumSum_ones,
                         CumSumOnesNVIDIATest,
                         ::testing::Combine(::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::Shape{32768}),
                                            ::testing::Values(std::int64_t{0}),
                                            ::testing::Values(false, true),   // exclusive
                                            ::testing::Values(false, true)),  // reverse
                         CumSumNVIDIATest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_CumSum_ones_strided,
                         CumSumOnesNVIDIATest,
                         ::testing::Combine(::testing::Values(ov::element::i32),
                                            ::testing::Values(ov::Shape{2, 3000, 2}),
                                            ::testing::Values(std::int64_t{1}),
                                            ::testing::Values(false, true),   // exclusive
                                            ::testing::Values(false, true)),  // reverse
                         CumSumNVIDIATest::getTestCaseName);

}  // namespace
