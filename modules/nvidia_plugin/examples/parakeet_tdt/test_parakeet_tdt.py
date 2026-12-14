# Copyright (C) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
import os

import numpy as np
import openvino as ov
import pytest
import torch
from parakeet_tdt import export_modules, greedy_decode
from transformers import ParakeetEncoderConfig, ParakeetForTDT, ParakeetTDTConfig


@pytest.fixture
def runtime(monkeypatch):
    # Numerical reference tests require FP32, rather than cuDNN's TF32 RNN
    # math. This affects only these tests, not the transcription defaults.
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    core = ov.Core()
    plugin = os.environ.get("OV_TDT_PLUGIN")
    if plugin:
        core.register_plugin(plugin, "NVIDIA")
    device = os.environ.get("OV_TDT_TEST_DEVICE", "CPU")
    return lambda graph: core.compile_model(
        graph, device, {"INFERENCE_PRECISION_HINT": ov.Type.f32}
    )


@pytest.fixture
def model():
    torch.manual_seed(23)
    encoder = ParakeetEncoderConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        subsampling_conv_channels=4,
        num_mel_bins=16,
        conv_kernel_size=5,
        dropout=0,
        attention_dropout=0,
        activation_dropout=0,
    )
    config = ParakeetTDTConfig(
        encoder_config=encoder,
        vocab_size=9,
        blank_token_id=8,
        decoder_hidden_size=12,
        num_decoder_layers=2,
    )
    config._attn_implementation = "eager"
    return ParakeetForTDT(config).eval()


@pytest.mark.parametrize("batch", [1, 3])
def test_step_matches_lstm_and_joint(model, batch):
    _, step = export_modules(model)
    token = torch.full((batch, 1), 3)
    hidden, cell = torch.randn(2, batch, 12), torch.randn(2, batch, 12)
    encoded = torch.randn(batch, 12)
    with torch.inference_mode():
        predicted, (expected_hidden, expected_cell) = model.decoder.lstm(
            model.decoder.embedding(token), (hidden, cell)
        )
        expected = model.joint(
            model.decoder.decoder_projector(predicted[:, 0]), encoded
        )
        actual = step(encoded, token, hidden, cell)
    for value, reference in zip(actual, (expected, expected_hidden, expected_cell)):
        torch.testing.assert_close(value, reference)


def test_openvino_export_and_dynamic_encoder(model, runtime):
    encoder, step = export_modules(model)
    with torch.inference_mode():
        graph = ov.convert_model(
            encoder,
            example_input=torch.randn(1, 40, 16),
            input=[ov.PartialShape([1, -1, 16])],
        )
        compiled = runtime(graph)
        for length in (31, 40, 57):
            features = torch.randn(1, length, 16)
            np.testing.assert_allclose(
                compiled([features.numpy()])[0],
                encoder(features).numpy(),
                atol=1e-5,
                rtol=1e-4,
            )
        inputs = (
            torch.randn(1, 12),
            torch.tensor([[3]]),
            torch.randn(2, 1, 12),
            torch.randn(2, 1, 12),
        )
        graph = ov.convert_model(step, example_input=inputs)
        compiled = runtime(graph)
        actual = compiled([value.numpy() for value in inputs])
        for index, expected in enumerate(step(*inputs)):
            np.testing.assert_allclose(
                actual[index], expected.numpy(), atol=1e-6, rtol=1e-4
            )


@pytest.mark.parametrize("bidirectional", [False, True])
def test_transpose_and_fused_lstm_compatibility(runtime, bidirectional):
    """Exercise CUDA graph capture and cuTENSOR-2 recurrent transposes."""
    torch.manual_seed(43)
    layer = torch.nn.LSTM(4, 6, batch_first=True, bidirectional=bidirectional).eval()
    directions = 2 if bidirectional else 1
    inputs = (
        torch.randn(2, 3, 4),
        (torch.randn(directions, 2, 6), torch.randn(directions, 2, 6)),
    )
    with torch.inference_mode():
        graph = ov.convert_model(layer, example_input=inputs)
        # Explicit shapes let OpenVINO recognize/fuse the recurrent graph;
        # example_input alone leaves this frontend's TensorIterator dynamic.
        graph.reshape(
            {
                index: ov.PartialShape(value.shape)
                for index, value in enumerate((inputs[0], inputs[1][0], inputs[1][1]))
            }
        )
        compiled = runtime(graph)
        expected, (hidden, cell) = layer(*inputs)
        for _ in range(2):
            actual = compiled(
                [inputs[0].numpy(), inputs[1][0].numpy(), inputs[1][1].numpy()]
            )
            for index, reference in enumerate((expected, hidden, cell)):
                np.testing.assert_allclose(
                    actual[index], reference.numpy(), atol=1e-5, rtol=1e-4
                )


def test_blank_preserves_state_and_duration_mapping():
    config = dict(
        num_decoder_layers=1,
        decoder_hidden_size=1,
        blank_token_id=2,
        vocab_size=3,
        durations=[0, 2],
        max_symbols_per_step=10,
    )
    calls = []

    def step(frame, token, hidden, cell):
        calls.append((int(frame[0, 0]), int(token[0, 0]), float(hidden.item())))
        # blank zero-duration -> frame 1; token zero-duration -> stay; blank
        # duration two -> frame 3; token duration two -> exit at frame 5.
        index = len(calls) - 1
        logits = np.full(5, -1, np.float32)
        logits[[2, 0, 2, 1][index]] = 1
        logits[3 + [0, 0, 1, 1][index]] = 1
        return logits, hidden + 1, cell + 1

    assert greedy_decode(np.arange(5).reshape(5, 1), step, config) == [0, 1]
    assert calls == [(0, 2, 0), (1, 2, 0), (1, 0, 1), (3, 0, 1)]


def test_stalled_decode_is_not_silently_truncated():
    config = dict(
        num_decoder_layers=1,
        decoder_hidden_size=1,
        blank_token_id=1,
        vocab_size=2,
        durations=[0],
        max_symbols_per_step=2,
    )
    with pytest.raises(RuntimeError, match="no frame progress"):
        greedy_decode(
            np.zeros((1, 1)), lambda x, t, h, c: (np.array([1, 0, 1]), h, c), config
        )
