# Pose Estimation Pipeline

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)

A custom **MediaPipe C++ pipeline** for human pose estimation. The project uses Google's [MediaPipe framework](https://github.com/google-ai-edge/mediapipe) as an upstream submodule and builds custom calculators, graphs, and models on top of it.

---


## Prerequisites

| Tool | Version |
|------|---------|
| [Bazel](https://bazel.build/) | ≥ 6.0 |
| GCC / Clang | GCC ≥ 9 or Clang ≥ 11 |
| OpenCV | ≥ 4.x |
| Python (scripts / experiments) | 3.9+ |

---

## Getting Started

### 1. Clone (with submodule)

```bash
git clone --recurse-submodules https://github.com/DeKUT-DSAIL/mediapipe-framework-for-pose-estimation.git
cd mediapipe-framework-for-pose-estimation
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

### 2. Install MediaPipe dependencies

Follow the [MediaPipe installation guide](https://ai.google.dev/edge/mediapipe/framework/getting_started/install) to set up Bazel and system libraries (OpenCV, FFmpeg, etc.).

### 3. Build the pipeline

```bash
bazel build //applications/pose_estimation:pose_estimation_main
```

### 4. Run the pipeline

```bash
bazel-bin/applications/pose_estimation/pose_estimation_main \
    --calculator_graph_config_file=custom/graphs/pose_estimation.pbtxt \
    --input_video_path=<path/to/video.mp4>
```

---

## Custom Calculators

| Calculator | Location | Purpose |
|-----------|----------|---------|
| `PreprocessingCalculator` | `custom/calculators/preprocessing/` | Resize & normalise input frames |
| `PoseInferenceCalculator` | `custom/calculators/pose_inference/` | Run pose model via TFLite |
| `PostprocessingCalculator` | `custom/calculators/postprocessing/` | Decode landmarks & render output |

---

## Models

Place model files (`.tflite`, `.pb`, etc.) under `models/`. Large model files should be managed with [Git LFS](https://git-lfs.github.com/) or [DVC](https://dvc.org/) — they are excluded from standard git tracking via `.gitignore`.

---

## Scripts

### `scripts/convert_to_tflite.py` — PyTorch → TFLite Converter

Converts a PyTorch pose-estimation model (`.pth`) to the TFLite format required by MediaPipe.

**Conversion pipeline:**
```
.pth  ──[torch.onnx.export]──►  .onnx
                                    │
                        [onnx-simplifier]
                                    │
              [onnx2tf]  ◄── handles NCHW→NHWC automatically
                                    │
                             .tflite  (FP32 / FP16 / INT8)
```

> **Why onnx2tf?**  Unlike the legacy `onnx-tf` tool, `onnx2tf` natively resolves the NCHW (PyTorch) → NHWC (TFLite) layout mismatch without inserting costly `Transpose` operations between every layer.

#### Install dependencies

```bash
source ~/main-venv/bin/activate
pip install -r scripts/requirements_convert.txt
```

#### Usage

```bash
# FP32 (no quantisation)
python scripts/convert_to_tflite.py \
    --input  models/pose_model.pth \
    --output models/pose_model.tflite \
    --height 256 --width 256

# FP16 quantisation (smaller model, same hardware support)
python scripts/convert_to_tflite.py \
    --input  models/pose_model.pth \
    --output models/pose_model_fp16.tflite \
    --height 256 --width 256 \
    --quantization fp16

# INT8 dynamic-range quantisation (no calibration data needed)
python scripts/convert_to_tflite.py \
    --input  models/pose_model.pth \
    --output models/pose_model_int8.tflite \
    --height 256 --width 256 \
    --quantization int8_dynamic

# INT8 full-integer quantisation (fastest on MCU/TPU — needs calibration images)
python scripts/convert_to_tflite.py \
    --input  models/pose_model.pth \
    --output models/pose_model_int8_full.tflite \
    --height 256 --width 256 \
    --quantization int8_full \
    --representative-data /path/to/calibration/images/

# State-dict checkpoint (supply model class)
python scripts/convert_to_tflite.py \
    --input  models/pose_state_dict.pth \
    --output models/pose_model.tflite \
    --height 256 --width 256 \
    --model-module custom.models.pose_net \
    --model-class  PoseNet
```

#### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | — | Path to `.pth` model file (**required**) |
| `--output` / `-o` | — | Destination `.tflite` path (**required**) |
| `--height` / `-H` | — | Input image height in pixels (**required**) |
| `--width` / `-W` | — | Input image width in pixels (**required**) |
| `--channels` / `-c` | `3` | Number of input channels (RGB = 3) |
| `--batch-size` / `-b` | `1` | Batch size for ONNX export |
| `--quantization` / `-q` | `none` | `none` \| `fp16` \| `int8_dynamic` \| `int8_full` |
| `--representative-data` | — | Dir of calibration images (for `int8_full`) |
| `--opset` | `17` | ONNX opset version |
| `--dynamic-axes` | off | Export with dynamic batch/spatial axes |
| `--no-simplify` | off | Skip onnx-simplifier step |
| `--validate` | off | Run a dummy inference on the output model |
| `--keep-intermediate` | off | Keep ONNX / SavedModel intermediate files |
| `--model-module` | — | Python module path (for state-dict checkpoints) |
| `--model-class` | — | Class name inside `--model-module` |
| `-v` / `--verbose` | off | Enable debug output |

---

## Acknowledgements

- [Google MediaPipe](https://github.com/google-ai-edge/mediapipe) — the underlying graph framework.
- [onnx2tf](https://github.com/PINTO0309/onnx2tf) — ONNX → TFLite converter with native NCHW→NHWC handling.
