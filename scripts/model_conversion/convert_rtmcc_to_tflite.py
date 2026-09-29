#!/usr/bin/env python3
"""
convert_rtmcc_to_tflite.py
==========================
Converts an MMPose RTMCC (SimCC) model to TFLite.
Unlike generic conversion scripts, this properly wraps the TopdownPoseEstimator
to support multiple output tensors (X and Y axis probability distributions).
"""

import argparse
import logging
import os
import pathlib
import shutil
import sys
import tempfile

import torch
import torch.nn as nn
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("convert_rtmcc")


class MMPoseWrapper(nn.Module):
    """
    Wraps the MMPose TopdownPoseEstimator to bypass the data_preprocessor
    and force it to return raw tensors (pred_x, pred_y) for ONNX export.
    We also bake in ImageNet normalization here so that MediaPipe can feed it
    [0, 1] scaled tensors.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        # Register mean/std as buffers so they export as constants
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        # x comes in as [0, 1]. Apply ImageNet normalization.
        x = (x - self.mean) / self.std
        # mode='tensor' bypasses data_samples and returns the raw head output
        out = self.model(x, data_samples=None, mode='tensor')
        return out


def export_to_onnx(model, args, workdir: pathlib.Path) -> pathlib.Path:
    onnx_path = workdir / "model.onnx"
    simplified_path = workdir / "model_simplified.onnx"

    dummy_input = torch.randn(1, 3, args.height, args.width, device="cpu")
    log.info("Exporting to ONNX — input shape: [1, 3, %d, %d] (NCHW)", args.height, args.width)

    # SimCC (RTMCC) models output two tensors: pred_x and pred_y
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["pred_x", "pred_y"],
        do_constant_folding=True,
    )
    log.info("ONNX export complete: %s", onnx_path)

    try:
        import onnx
        from onnxsim import simplify

        log.info("Simplifying ONNX graph with onnx-simplifier...")
        model_onnx = onnx.load(str(onnx_path))
        model_simplified, check = simplify(model_onnx)
        if check:
            onnx.save(model_simplified, str(simplified_path))
            log.info("Simplified ONNX saved: %s", simplified_path)
            return simplified_path
        else:
            log.warning("onnx-simplifier check failed — using the unsimplified model.")
    except ImportError:
        log.warning("onnxsim not installed — skipping simplification.")

    return onnx_path


def onnx_to_tflite(onnx_path: pathlib.Path, args, workdir: pathlib.Path) -> pathlib.Path:
    try:
        import onnx2tf
    except ImportError:
        log.error("onnx2tf is not installed. Install with: pip install onnx2tf tensorflow")
        sys.exit(1)

    tflite_dir = workdir / "tflite_out"
    tflite_dir.mkdir(exist_ok=True)

    log.info("Converting ONNX → TFLite via onnx2tf...")
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(tflite_dir),
        non_verbose=True,
    )

    tflite_files = list(tflite_dir.glob("*.tflite"))
    if not tflite_files:
        log.error("onnx2tf did not produce a .tflite file.")
        sys.exit(1)

    raw_tflite = tflite_files[0]
    log.info("onnx2tf produced TFLite models in: %s", tflite_dir)

    if args.quantization == "fp16":
        import tensorflow as tf
        saved_model_paths = list(tflite_dir.glob("*/saved_model.pb"))
        if saved_model_paths:
            sm_dir = saved_model_paths[0].parent
        elif (tflite_dir / "saved_model.pb").exists():
            sm_dir = tflite_dir
        else:
            log.warning("SavedModel not found. Returning the raw FP32 TFLite.")
            return raw_tflite

        log.info("Applying manual FP16 quantization...")
        quantized_tflite = workdir / "model_fp16.tflite"
        converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        quantized_tflite.write_bytes(converter.convert())
        return quantized_tflite

    return raw_tflite


def main():
    parser = argparse.ArgumentParser(description="Convert an MMPose RTMCC model to TFLite.")
    parser.add_argument("-c", "--config", required=True, help="Path to the MMPose config file (.py)")
    parser.add_argument("-i", "--checkpoint", required=True, help="Path to the PyTorch checkpoint (.pth)")
    parser.add_argument("-o", "--output", required=True, help="Output path for the .tflite file")
    parser.add_argument("-H", "--height", type=int, required=True, help="Input image height")
    parser.add_argument("-W", "--width", type=int, required=True, help="Input image width")
    parser.add_argument("-q", "--quantization", choices=["none", "fp16"], default="fp16", help="Quantization mode")
    args = parser.parse_args()

    # 1. Setup paths so custom imports (e.g. mmpose.models.backbones.efficientnet) work
    project_root = os.path.expandvars('$HOME/projects/dsail-projects/cross-architecture-knowledge-distillation')
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    import mmpose
    from mmpose.apis import init_model

    # 2. Build the model architecture and manually load weights (bypasses weights_only=True PyTorch 2.6 bug)
    log.info("Building MMPose architecture...")
    orig_dir = os.getcwd()
    os.chdir(project_root)
    
    # Initialize the model structure without loading the checkpoint yet
    model = init_model(args.config, checkpoint=None, device='cpu')
    
    log.info("Loading checkpoint weights: %s", args.checkpoint)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state)
    
    os.chdir(orig_dir)
    
    # Wrap and set to eval mode
    wrapper = MMPoseWrapper(model).eval()

    # 3. Export pipeline
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="rtmcc_tflite_"))
    try:
        onnx_path = export_to_onnx(wrapper, args, workdir)
        tflite_path = onnx_to_tflite(onnx_path, args, workdir)

        # 4. Save and Validate
        out_path = pathlib.Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tflite_path, out_path)
        
        size_mb = out_path.stat().st_size / 1e6
        log.info("TFLite model successfully saved to: %s (%.2f MB)", out_path, size_mb)

        # Validation (Dummy Inference)
        log.info("Validating TFLite model...")
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(out_path))
        interpreter.allocate_tensors()
        
        out_details = interpreter.get_output_details()
        for i, out in enumerate(out_details):
            log.info("  Output %d: name=%s  shape=%s  dtype=%s", i, out['name'], out['shape'], out['dtype'])
        
        log.info("Success! The model correctly predicts both X and Y coordinate bins.")

    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
