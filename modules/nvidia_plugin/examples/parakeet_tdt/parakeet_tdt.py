# Copyright (C) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""Export and run Parakeet TDT with OpenVINO (CPU or the NVIDIA plugin)."""

import argparse
import json
from pathlib import Path

import numpy as np


def greedy_decode(encoded, step, config):
    """Decode one unpadded utterance; commit prediction state only on a token.

    State represents the prefix *before* consuming ``token``. On blank we
    recompute that same prediction at the next frame, without advancing the
    LSTM. This also handles the initial blank/BOS without a special cache.
    """
    hidden = np.zeros(
        (config["num_decoder_layers"], 1, config["decoder_hidden_size"]), np.float32
    )
    cell = np.zeros_like(hidden)
    token = config["blank_token_id"]
    frame, symbols = 0, 0
    tokens = []
    durations = config["durations"]
    while frame < len(encoded):
        logits, next_hidden, next_cell = step(
            encoded[frame : frame + 1], np.array([[token]], np.int64), hidden, cell
        )
        logits = np.asarray(logits).reshape(-1)
        predicted = int(logits[: config["vocab_size"]].argmax())
        advance = durations[int(logits[config["vocab_size"] :].argmax())]
        if predicted == config["blank_token_id"]:
            advance = max(advance, 1)
        else:
            tokens.append(predicted)
            token, hidden, cell = predicted, next_hidden, next_cell
        symbols = symbols + 1 if advance == 0 else 0
        if symbols >= config["max_symbols_per_step"]:
            raise RuntimeError(
                "TDT made no frame progress; refusing to return a truncated transcript"
            )
        frame += advance
    return tokens


def export_modules(model):
    """Build traceable encoder and stateless prediction/joint modules."""
    import torch

    class Encoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.encoder = model.encoder
            self.projector = model.encoder_projector

        def forward(self, features):
            return self.projector(self.encoder(features).last_hidden_state)

    class Step(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.decoder
            self.joint = model.joint

        def forward(self, encoded, token, hidden, cell):
            # Explicit single-step LSTM equations avoid backend-specific fused
            # recurrent operators and preserve PyTorch's i/f/g/o gate order.
            batch = token.shape[0]
            x = self.decoder.embedding(token).reshape(batch, -1)
            next_hidden, next_cell = [], []
            for index in range(self.decoder.lstm.num_layers):
                lstm = self.decoder.lstm
                gates = torch.nn.functional.linear(
                    x,
                    getattr(lstm, f"weight_ih_l{index}"),
                    getattr(lstm, f"bias_ih_l{index}"),
                ) + torch.nn.functional.linear(
                    hidden[index : index + 1].reshape(batch, -1),
                    getattr(lstm, f"weight_hh_l{index}"),
                    getattr(lstm, f"bias_hh_l{index}"),
                )
                i, f, g, o = gates.chunk(4, -1)
                c = (
                    f.sigmoid() * cell[index : index + 1].reshape(batch, -1)
                    + i.sigmoid() * g.tanh()
                )
                x = o.sigmoid() * c.tanh()
                next_hidden.append(x)
                next_cell.append(c)
            prediction = self.decoder.decoder_projector(x)
            logits = self.joint(prediction, encoded)
            return logits, torch.stack(next_hidden), torch.stack(next_cell)

    return Encoder(model).eval(), Step(model).eval()


def export_model(model_id, output):
    import openvino as ov
    import torch
    from transformers import AutoModelForTDT, AutoProcessor

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = AutoModelForTDT.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    config = model.config.to_dict()
    if config["model_type"] != "parakeet_tdt":
        raise ValueError("Only Parakeet TDT checkpoints are supported")
    layers, hidden = config["num_decoder_layers"], config["decoder_hidden_size"]
    mel = config["encoder_config"]["num_mel_bins"]
    encoder_module, step_module = export_modules(model)
    with torch.inference_mode():
        encoder = ov.convert_model(
            encoder_module,
            example_input=torch.zeros(1, 80, mel),
            input=[ov.PartialShape([-1, -1, mel])],
        )
        step = ov.convert_model(
            step_module,
            example_input=(
                torch.zeros(1, hidden),
                torch.zeros(1, 1, dtype=torch.int64),
                torch.zeros(layers, 1, hidden),
                torch.zeros(layers, 1, hidden),
            ),
            input=[
                ov.PartialShape([-1, hidden]),
                ov.PartialShape([-1, 1]),
                ov.PartialShape([layers, -1, hidden]),
                ov.PartialShape([layers, -1, hidden]),
            ],
        )
    ov.save_model(encoder, output / "encoder.xml", compress_to_fp16=False)
    ov.save_model(step, output / "step.xml", compress_to_fp16=False)
    (output / "tdt_config.json").write_text(json.dumps(config, indent=2) + "\n")
    AutoProcessor.from_pretrained(model_id).save_pretrained(output)


class ParakeetTDT:
    def __init__(self, directory, device="NVIDIA", plugin_path=None):
        import openvino as ov
        from transformers import AutoProcessor

        directory = Path(directory)
        self.config = json.loads((directory / "tdt_config.json").read_text())
        core = ov.Core()
        if plugin_path is not None:
            core.register_plugin(str(Path(plugin_path).resolve()), "NVIDIA")
        if not any(
            device == name or name.startswith(device + ".")
            for name in core.available_devices
        ):
            raise RuntimeError(
                f"Device {device!r} is unavailable: {core.available_devices}. "
                "NVIDIA requires its separately built OpenVINO plugin; "
                "no CPU fallback is used."
            )
        options = {"INFERENCE_PRECISION_HINT": ov.Type.f32}
        self.encoder = core.compile_model(directory / "encoder.xml", device, options)
        self.step = core.compile_model(directory / "step.xml", device, options)
        self.processor = AutoProcessor.from_pretrained(directory)

    def transcribe(self, audio, sample_rate):
        expected = self.processor.feature_extractor.sampling_rate
        if sample_rate != expected or audio.ndim != 1 or not len(audio):
            raise ValueError(f"Expected nonempty mono audio at {expected} Hz")
        features = self.processor(audio, sampling_rate=sample_rate, return_tensors="np")
        # Single utterance: remove feature padding before the encoder so that
        # its attention never treats padded frames as valid speech.
        length = int(features.attention_mask[0].sum())
        encoded = self.encoder(
            [features.input_features[:, :length].astype(np.float32)]
        )[0][0]

        def step(frame, token, hidden, cell):
            result = self.step([frame, token, hidden, cell])
            # OpenVINO reuses request output storage; state crosses calls.
            return tuple(result[index].copy() for index in range(3))

        tokens = greedy_decode(encoded, step, self.config)
        return self.processor.tokenizer.decode(tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v3")
    export.add_argument("--output", required=True)
    run = subparsers.add_parser("transcribe")
    run.add_argument("--model-dir", required=True)
    run.add_argument("--device", choices=["CPU", "NVIDIA"], default="NVIDIA")
    run.add_argument(
        "--plugin", help="Path to a separately built libopenvino_nvidia_gpu_plugin.so"
    )
    run.add_argument("audio", nargs="+")
    args = parser.parse_args()
    if args.command == "export":
        export_model(args.model, args.output)
    else:
        import soundfile as sf

        model = ParakeetTDT(args.model_dir, args.device, args.plugin)
        for path in args.audio:
            audio, sample_rate = sf.read(path, dtype="float32")
            print(
                json.dumps(
                    {"file": path, "text": model.transcribe(audio, sample_rate)},
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
