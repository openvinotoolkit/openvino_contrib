// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/transpose.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "cuda_test_constants.hpp"
#include "nvidia/properties.hpp"
#include "openvino/op/parameter.hpp"
#include "single_op_tests/transpose.hpp"

namespace {

using namespace ov::test;
using namespace ov::test::utils;
using ov::test::TransposeLayerTest;

const std::vector<ov::element::Type> model_types = {
    ov::element::f16,
    ov::element::f32,
};

const std::vector<std::vector<ov::Shape>> input_shapes = {
    {{256, 3, 100, 100}},
    {{1, 2048, 1, 1}},
};
const std::vector<std::vector<ov::Shape>> general_order_shapes = {{{2, 3, 4, 5}}};

const std::vector<std::vector<size_t>> input_order = {
    std::vector<size_t>{0, 3, 2, 1},
    // Empty inputs are currently unsupported in nvidia_gpu.
    //        std::vector<size_t>{},
};

const auto params = testing::Combine(testing::ValuesIn(input_order),
                                     testing::ValuesIn(model_types),
                                     testing::ValuesIn(static_shapes_to_test_representation(input_shapes)),
                                     testing::Values(DEVICE_NVIDIA));

INSTANTIATE_TEST_CASE_P(smoke_Transpose,
                        TransposeLayerTest,
                        params,
                        TransposeLayerTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_TransposeGeneralOrder,
                         TransposeLayerTest,
                         testing::Combine(testing::Values(std::vector<size_t>{2, 0, 3, 1}),
                                          testing::ValuesIn(model_types),
                                          testing::ValuesIn(static_shapes_to_test_representation(general_order_shapes)),
                                          testing::Values(DEVICE_NVIDIA)),
                         TransposeLayerTest::getTestCaseName);

TEST(TransposeRuntimeOrder, WithCudaGraphEnabled) {
    using ov::op::v0::Parameter;
    const auto data = std::make_shared<Parameter>(ov::element::f32, ov::Shape{2, 2});
    const auto order = std::make_shared<Parameter>(ov::element::i64, ov::Shape{2});
    const auto transpose = std::make_shared<ov::op::v1::Transpose>(data, order);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{transpose}, ov::ParameterVector{data, order});
    const auto core = PluginCache::get().core(DEVICE_NVIDIA);
    auto compiled = core->compile_model(
        model, DEVICE_NVIDIA, ov::nvidia_gpu::use_cuda_graph(true), ov::hint::inference_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    const std::array<float, 4> input{1, 2, 3, 4};
    std::copy(input.begin(), input.end(), request.get_input_tensor(0).data<float>());

    const auto check = [&](const std::array<std::int64_t, 2>& perm, const std::array<float, 4>& expected) {
        std::copy(perm.begin(), perm.end(), request.get_input_tensor(1).data<std::int64_t>());
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{2, 2}));
        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), output.data<const float>()));
    };
    check({0, 1}, input);
    check({1, 0}, {1, 3, 2, 4});
    check({0, 1}, input);
}

}  // namespace
