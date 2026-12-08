// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/lstm_sequence.hpp"

#include "cuda_test_constants.hpp"

namespace {

using ov::test::LSTMSequenceTest;
using ov::test::utils::DEVICE_NVIDIA;
using ov::test::utils::InputLayerType;
using ov::test::utils::SequenceTestsMode;

// Multiple batches and directions exercise the state and sequence layout adapters.
INSTANTIATE_TEST_SUITE_P(smoke_LSTMSequenceBidirectionalLayout,
                         LSTMSequenceTest,
                         testing::Combine(testing::Values(SequenceTestsMode::PURE_SEQ),
                                          testing::Values(4),  // Sequence length
                                          testing::Values(3),  // Batch size
                                          testing::Values(5),  // Hidden size
                                          testing::Values(7),  // Input size
                                          testing::Values(std::vector<std::string>{"sigmoid", "tanh", "tanh"}),
                                          testing::Values(0.f),
                                          testing::Values(ov::op::RecurrentSequenceDirection::BIDIRECTIONAL),
                                          testing::Values(InputLayerType::CONSTANT),
                                          testing::Values(ov::element::f32),
                                          testing::Values(DEVICE_NVIDIA)),
                         LSTMSequenceTest::getTestCaseName);

}  // namespace
