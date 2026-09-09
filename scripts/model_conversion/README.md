# Model Conversion Guide: PyTorch to TensorFlow Lite (TFLite)

This directory contains the model conversion scripts for deploying PyTorch models into the MediaPipe C++ framework:

1. **`convert_yolox_detector_to_tflite.py`**: Converts the GolfPose 1-class YOLOX-S detector model from MMDetection to TFLite.
2. **`convert_to_tflite.py`**: Converts top-down human pose estimation models (e.g., EfficientNet-B0 / EfficientNet-B3 with CBAM) to TFLite.
3. **`requirements_convert.txt`**: Python dependency requirements for conversion.

---

## 1. Prerequisites & Environment Setup

The conversion pipeline requires PyTorch, MMDetection (for the detector), ONNX, onnx-simplifier, onnx2tf, and TensorFlow.

If you already have a virtual environment (e.g. `~/main-venv`), ensure it is activated:
```bash
source ~/main-venv/bin/activate
```

Or install the required packages:
```bash
pip install -r scripts/model_conversion/requirements_convert.txt
```

---

## 2. Using the Makefile

The root `Makefile` provides convenient shortcuts. When running these targets, if `VENV` is not provided, you will be prompted to enter the path to your virtual environment:

### A. Run Model & Geometry Unit Tests
```bash
make test-model
# Prompt: Enter path to python virtual environment (e.g. ~/main-venv):
```
Or pass it directly as a variable:
```bash
make test-model VENV=~/main-venv
```

### B. Convert GolfPose YOLOX Detector
Converts the MMDetection YOLOX model to TFLite with multi-level anchor decoding (strides 8, 16, 32):
```bash
make convert-detector
```
To override paths:
```bash
make convert-detector \
    VENV=~/main-venv \
    CONFIG=/path/to/golfpose_detector_1cls_yolox_s.py \
    CHECKPOINT=/path/to/golfpose_detector_1cls_yolox_s.pth \
    OUTPUT=models/weights/golfpose_detector_1cls_yolox_s.tflite
```

### C. Convert Pose Estimation Model
Converts a top-down pose estimation model (EfficientNet):
```bash
make convert-pose \
    VENV=~/main-venv \
    INPUT=models/weights/efficientnet_b0.pth \
    OUTPUT=models/weights/efficientnet_b0.tflite \
    HEIGHT=256 WIDTH=192
```

---

## 3. Direct CLI Usage

### A. GolfPose YOLOX Detector Conversion
```bash
source ~/main-venv/bin/activate

python3 scripts/model_conversion/convert_yolox_detector_to_tflite.py \
    --config /GolfPose/configs/mmdet/golfpose_detector_1cls_yolox_s.py \
    --checkpoint /path/to/checkpoints/golfpose/golfpose_detector_1cls_yolox_s.pth \
    --output models/weights/golfpose_detector_1cls_yolox_s.tflite \
    --validate
```

#### Tensor Signatures of the Generated Detector:
- **Input**: `input` shape `[1, 640, 640, 3]` (Float32 in range $[0, 255]$, RGB)
- **Output 0**: `boxes` shape `[1, 8400, 4]` (Float32 normalized $[x_{min}, y_{min}, x_{max}, y_{max}]$ in $[0, 1]$)
- **Output 1**: `scores` shape `[1, 8400, 1]` (Float32 golfer confidence $\in [0, 1]$)

### B. Pose Estimation Model Conversion
```bash
source ~/main-venv/bin/activate

python3 scripts/model_conversion/convert_to_tflite.py \
    --input models/weights/efficientnet_b0.pth \
    --output models/weights/efficientnet_b0.tflite \
    --height 256 \
    --width 192 \
    --validate
```

---

## 4. Quantization Modes

Both conversion scripts support quantisation via `--quantization`:
- `none` (default): 32-bit float (FP32).
- `fp16`: 16-bit half-precision weights.
- `int8_dynamic`: 8-bit dynamic-range quantization.
- `int8_full`: 8-bit full-integer quantization (requires `--representative-data`).
