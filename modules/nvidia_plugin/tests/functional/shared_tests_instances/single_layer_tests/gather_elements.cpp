// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "openvino/op/constant.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

#include "cuda_test_constants.hpp"

namespace {
using namespace ov::test;
using namespace ov::test::utils;

// data precision, data shape, indices shape, axis, indices precision
using GatherElementsParams = std::tuple<ov::element::Type, ov::Shape, ov::Shape, std::int64_t, ov::element::Type>;

class GatherElementsNVIDIATest : public ov::test::SubgraphBaseTest,
                                 public testing::WithParamInterface<GatherElementsParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatherElementsParams>& obj) {
        const auto& [precision, data_shape, indices_shape, axis, indices_precision] = obj.param;
        std::ostringstream result;
        result << "prec=" << precision << "_data=" << ov::test::utils::vec2str(data_shape)
               << "_idx=" << ov::test::utils::vec2str(indices_shape) << "_axis=" << axis
               << "_idxprec=" << indices_precision;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = DEVICE_NVIDIA;
        const auto& [precision, data_shape, indices_shape, axis, indices_precision] = GetParam();
        axis_ = axis < 0 ? axis + static_cast<std::int64_t>(data_shape.size()) : axis;
        data_axis_dim_ = data_shape[axis_];

        init_input_shapes(ov::test::static_shapes_to_test_representation(std::vector<ov::Shape>{data_shape}));
        auto data = std::make_shared<ov::op::v0::Parameter>(precision, inputDynamicShapes[0]);
        // indices are a parameter so the framework compares the full op; filled
        // in generate_inputs with valid values (negative ones included) along the gathered axis.
        indices_shape_ = indices_shape;
        auto indices = std::make_shared<ov::op::v0::Parameter>(indices_precision, indices_shape);
        auto gather = std::make_shared<ov::op::v6::GatherElements>(data, indices, axis);
        auto result = std::make_shared<ov::op::v0::Result>(gather);
        function = std::make_shared<ov::Model>(ov::ResultVector{result},
                                               ov::ParameterVector{data, indices},
                                               "GatherElements");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        // data: spread values
        {
            const auto& fi = funcInputs[0];
            ov::Tensor t{fi.get_element_type(), targetInputStaticShapes[0]};
            const size_t n = ov::shape_size(targetInputStaticShapes[0]);
            if (fi.get_element_type() == ov::element::f16) {
                auto* p = t.data<ov::float16>();
                for (size_t k = 0; k < n; ++k) p[k] = ov::float16(static_cast<float>(k % 23) - 11.0f);
            } else {
                auto* p = t.data<float>();
                for (size_t k = 0; k < n; ++k) p[k] = static_cast<float>(k % 23) - 11.0f;
            }
            inputs.insert({fi.get_node_shared_ptr(), t});
        }
        // indices: valid coordinates in [-data_axis_dim, data_axis_dim)
        {
            const auto& fi = funcInputs[1];
            ov::Tensor t{fi.get_element_type(), indices_shape_};
            const size_t n = ov::shape_size(indices_shape_);
            const auto value = [this](size_t k) {
                return static_cast<std::int64_t>(k % static_cast<size_t>(2 * data_axis_dim_)) - data_axis_dim_;
            };
            if (fi.get_element_type() == ov::element::i64) {
                auto* p = t.data<std::int64_t>();
                for (size_t k = 0; k < n; ++k) p[k] = value(k);
            } else {
                auto* p = t.data<std::int32_t>();
                for (size_t k = 0; k < n; ++k) p[k] = static_cast<std::int32_t>(value(k));
            }
            inputs.insert({fi.get_node_shared_ptr(), t});
        }
    }

private:
    std::int64_t axis_{};
    std::int64_t data_axis_dim_{};
    ov::Shape indices_shape_{};
};

TEST_P(GatherElementsNVIDIATest, Inference) {
    run();
}

const std::vector<ov::element::Type> precisions = {ov::element::f32, ov::element::f16};

INSTANTIATE_TEST_SUITE_P(
    smoke_GatherElements,
    GatherElementsNVIDIATest,
    ::testing::Values(GatherElementsParams{ov::element::f32, ov::Shape{3, 4}, ov::Shape{3, 2}, 1, ov::element::i32},
                      GatherElementsParams{ov::element::f32, ov::Shape{3, 4}, ov::Shape{5, 4}, 0, ov::element::i64},
                      GatherElementsParams{ov::element::f16, ov::Shape{2, 3, 4}, ov::Shape{2, 3, 6}, 2, ov::element::i32},
                      GatherElementsParams{ov::element::f16, ov::Shape{2, 3, 4}, ov::Shape{2, 5, 4}, 1, ov::element::i64},
                      GatherElementsParams{ov::element::f32, ov::Shape{4, 5}, ov::Shape{4, 5}, -1, ov::element::i32}),
    GatherElementsNVIDIATest::getTestCaseName);

}  // namespace
