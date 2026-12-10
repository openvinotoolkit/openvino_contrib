// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "shared_test_classes/base/ov_subgraph.hpp"

#include "openvino/op/gather_nd.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

#include "cuda_test_constants.hpp"

namespace {
using namespace ov::test;
using namespace ov::test::utils;

// data precision, data shape, indices shape, batch_dims, indices precision, opset version (5 or 8)
using GatherNDParams = std::tuple<ov::element::Type, ov::Shape, ov::Shape, std::size_t, ov::element::Type, int>;

class GatherNDNVIDIATest : public ov::test::SubgraphBaseTest, public testing::WithParamInterface<GatherNDParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatherNDParams>& obj) {
        const auto& [precision, data_shape, indices_shape, batch_dims, indices_precision, version] = obj.param;
        std::ostringstream result;
        result << "prec=" << precision << "_data=" << ov::test::utils::vec2str(data_shape)
               << "_idx=" << ov::test::utils::vec2str(indices_shape) << "_batch=" << batch_dims
               << "_idxprec=" << indices_precision << "_v" << version;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = DEVICE_NVIDIA;
        const auto& [precision, data_shape, indices_shape, batch_dims, indices_precision, version] = GetParam();
        data_shape_ = data_shape;
        indices_shape_ = indices_shape;
        batch_dims_ = batch_dims;
        // GatherND-8 accepts indices in [-dim, dim), GatherND-5 only in [0, dim).
        negative_indices_ = version == 8;

        init_input_shapes(ov::test::static_shapes_to_test_representation(std::vector<ov::Shape>{data_shape}));
        auto data = std::make_shared<ov::op::v0::Parameter>(precision, inputDynamicShapes[0]);
        auto indices = std::make_shared<ov::op::v0::Parameter>(indices_precision, indices_shape);
        std::shared_ptr<ov::Node> gather;
        if (version == 5) {
            gather = std::make_shared<ov::op::v5::GatherND>(data, indices, batch_dims);
        } else {
            gather = std::make_shared<ov::op::v8::GatherND>(data, indices, batch_dims);
        }
        auto result = std::make_shared<ov::op::v0::Result>(gather);
        function =
            std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{data, indices}, "GatherND");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInputs = function->inputs();
        // data
        {
            const auto& fi = funcInputs[0];
            ov::Tensor t{fi.get_element_type(), targetInputStaticShapes[0]};
            const size_t n = ov::shape_size(targetInputStaticShapes[0]);
            if (fi.get_element_type() == ov::element::f16) {
                auto* p = t.data<ov::float16>();
                for (size_t k = 0; k < n; ++k) p[k] = ov::float16(static_cast<float>(k % 23) - 11.0f);
            } else if (fi.get_element_type() == ov::element::i32) {
                auto* p = t.data<int32_t>();
                for (size_t k = 0; k < n; ++k) p[k] = static_cast<int32_t>(k);
            } else {
                auto* p = t.data<float>();
                for (size_t k = 0; k < n; ++k) p[k] = static_cast<float>(k % 23) - 11.0f;
            }
            inputs.insert({fi.get_node_shared_ptr(), t});
        }
        // indices: each L-tuple component valid for its indexed data dim (every other tuple
        // negative when the opset allows it)
        {
            const auto& fi = funcInputs[1];
            ov::Tensor t{fi.get_element_type(), indices_shape_};
            const size_t n = ov::shape_size(indices_shape_);
            const size_t L = indices_shape_.back();
            const auto value = [this, L](size_t k) {
                const size_t l = k % L;
                const auto dim = static_cast<std::int64_t>(data_shape_[batch_dims_ + l]);
                const auto coord = static_cast<std::int64_t>((k / L + l) % static_cast<size_t>(dim));
                return (negative_indices_ && (k / L) % 2 == 1) ? coord - dim : coord;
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
    ov::Shape data_shape_{};
    ov::Shape indices_shape_{};
    std::size_t batch_dims_{};
    bool negative_indices_{};
};

TEST_P(GatherNDNVIDIATest, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_GatherND,
    GatherNDNVIDIATest,
    ::testing::Values(
        GatherNDParams{ov::element::f32, ov::Shape{4, 3}, ov::Shape{2, 1}, 0, ov::element::i32, 8},     // slice rows
        GatherNDParams{ov::element::f32, ov::Shape{4, 3}, ov::Shape{2, 2}, 0, ov::element::i64, 8},     // full index
        GatherNDParams{ov::element::f16, ov::Shape{2, 3, 4}, ov::Shape{2, 2}, 0, ov::element::i32, 8},  // index 2 dims
        GatherNDParams{ov::element::f32, ov::Shape{2, 3, 4}, ov::Shape{5, 3}, 0, ov::element::i64, 8},  // index all 3
        GatherNDParams{ov::element::f32, ov::Shape{2, 3, 4}, ov::Shape{2, 1}, 1, ov::element::i32, 8},  // batch_dims=1
        GatherNDParams{ov::element::i32, ov::Shape{6}, ov::Shape{3, 1}, 0, ov::element::i32, 8},
        GatherNDParams{ov::element::f32, ov::Shape{2, 3, 4}, ov::Shape{2, 2, 1}, 1, ov::element::i64, 5},  // v5 batch
        GatherNDParams{ov::element::f32, ov::Shape{2, 3, 4, 5}, ov::Shape{2, 3, 1}, 2, ov::element::i32, 5},
        GatherNDParams{ov::element::f16, ov::Shape{4, 3}, ov::Shape{3, 2}, 0, ov::element::i32, 5}),
    GatherNDNVIDIATest::getTestCaseName);

}  // namespace
