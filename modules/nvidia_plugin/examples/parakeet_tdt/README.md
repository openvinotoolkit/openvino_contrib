# Parakeet TDT with OpenVINO

Experimental offline FP32 greedy transcription for public Transformers Parakeet
TDT checkpoints. The encoder and stateless prediction/joint step are exported to
OpenVINO IR. The LSTM step uses explicit gate equations. All neural-network
inference uses OpenVINO; feature extraction and token decoding use the original
Transformers processor.

```sh
pip install 'openvino>=2026.0' 'transformers>=5.19.0' torch numpy soundfile pytest
python parakeet_tdt.py export --output /tmp/parakeet-openvino
python parakeet_tdt.py transcribe --model-dir /tmp/parakeet-openvino \
  --device NVIDIA audio.wav
```

The normal OpenVINO pip wheel does **not** include the NVIDIA plugin. Build and
register the plugin following [its build guide](../../README.md), using a matching
OpenVINO core and Python bindings. The device name is `NVIDIA`, not `GPU` (which
normally selects Intel's GPU plugin). Missing NVIDIA support is an error; there
is no automatic CPU fallback. If the library is not registered globally, pass
`--plugin /path/to/libopenvino_nvidia_gpu_plugin.so` to `transcribe`.

For an explicit CPU correctness check:

```sh
python parakeet_tdt.py transcribe --model-dir /tmp/parakeet-openvino \
  --device CPU audio.wav
pytest -q test_parakeet_tdt.py
```

The tests compare the exported encoder at several dynamic lengths and the
prediction/joint step against PyTorch, and check blank-state preservation,
duration mapping, and no-progress errors. CPU correctness does not establish
NVIDIA-plugin correctness or performance.

To run these numerical checks on NVIDIA instead of CPU, use matching source-built
OpenVINO Python bindings and set:

```sh
OV_TDT_TEST_DEVICE=NVIDIA \
OV_TDT_PLUGIN=/path/to/libopenvino_nvidia_gpu_plugin.so \
  pytest -q test_parakeet_tdt.py
```

The numerical-test fixture disables TF32 for strict FP32 comparison. Normal
transcription retains the backend's default math settings.

The full public TDT v3 checkpoint produced transcripts identical to Transformers
for three LibriSpeech clips on both CPU and RTX PRO 5000 Blackwell. This is a
small correctness check, not a WER qualification or throughput claim.
The six numerical cases also pass on NVIDIA with TF32 disabled, including
static unidirectional and bidirectional recurrent state transposes.

Current scope: batch size one, mono audio at the processor's sampling rate,
offline greedy decoding. There is no automatic chunking, serving layer,
quantization, or CUDA-graph optimization. Start with short audio clips. A
no-progress decode raises an error instead of returning a truncated transcript.
The model's weight license is separate from this example's Apache-2.0 code;
the public TDT v3 checkpoint uses CC-BY-4.0.

An additional unconstrained PyTorch LSTM export exposed a crash in the plugin's
dynamic `TensorIteratorOp::resolveInternalPointers` path on the tested stack.
This example avoids that operator by explicitly unrolling its single-step LSTM.
The separate recurrent compatibility test uses static shapes; do not infer
general dynamic-loop support from the TDT results.

The exported encoder and step IRs also expose a dynamic batch axis; the
transcription CLI still handles one utterance at a time. Custom batched callers
must use equal valid feature lengths or implement proper attention masking.
On the tested RTX PRO/CUDA 13 stack, batched CUDA-graph capture can fail in
`cudnnConvolutionForward`; explicitly setting `NVIDIA_USE_CUDA_GRAPH=False`
allows the eager path to run. Neither operation tuning nor warming a separate
eager compiled model resolved that capture failure. The NVIDIA plugin currently
accepts only FP16 and FP32 inference-precision hints, not FP8 or NVFP4.
