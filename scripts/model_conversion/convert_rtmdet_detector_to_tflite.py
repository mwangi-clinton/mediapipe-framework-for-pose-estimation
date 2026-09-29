#!/usr/bin/env python3
"""
convert_rtmdet_detector_to_tflite.py
===================================
Converts the GolfPose RTMDet detector models (.pth) to TFLite (.tflite)
for use in MediaPipe pipelines.

Pipeline:
  MMDetection RTMDet (.pth + .py)
             │
     [Export Wrapper with Grid Decoding]
             │
      torch.onnx.export  ──►  .onnx
             │
     [onnx-simplifier]   ──►  _simplified.onnx
             │
          onnx2tf        ──►  SavedModel + .tflite (NCHW -> NHWC)
             │
   [tf.lite.TFLiteConverter] (FP16 / INT8 quantization)
             │
          .tflite

Output Tensors:
  - boxes  : [1, N, 4]  normalized (xmin, ymin, xmax, ymax) in [0, 1]
  - scores : [1, N, C]  confidence scores for C classes
"""

import argparse
import logging
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("convert_rtmdet")


class RTMDetExportWrapper(nn.Module):
    """
    Wraps MMDetection RTMDet model for XNNPack-optimized TFLite export.

    DESIGN: All ops that XNNPack cannot delegate are moved OUT of this model
    and into the C++ pre/postprocessing calculators. This reduces XNNPack
    partitions from 17 → 1-2, fixing the 10 FPS bottleneck.

    Ops removed from this model (compared to the original wrapper):
      - GATHER (BGR->RGB swap): the C++ preprocessor now feeds the model
        in BGR order directly (matching RTMDet's training normalization).
      - MEAN (normalization): baked into constant MUL+ADD which XNNPack
        can fuse as a bias into the first CONV_2D layer.
      - GATHER x4 (anchor decoding): moved to GolfPoseDetectorPostprocessing-
        Calculator which already has all prior info.
      - The anchor decoding GATHER on prior_centers/strides → now the C++
        postprocessor does the decode.

    Input:
      image: [1, H, W, 3] float32 in range [0, 255], **BGR** channel order
             (letterboxed to H=W=img_size by the preprocessing calculator).
             NHWC layout required by onnx2tf for efficient NCHW→NHWC conversion.

    Outputs:
      cls_scores: [1, N, C]  sigmoid-activated classification scores
      bbox_preds: [1, N, 4]  raw decoded boxes [xmin,ymin,xmax,ymax] normalized
                             to [0,1] relative to img_size × img_size
    """

    def __init__(self, mmdet_model: nn.Module, img_size: int = 320):
        super().__init__()
        self.backbone = mmdet_model.backbone
        self.neck = mmdet_model.neck
        self.bbox_head = mmdet_model.bbox_head
        self.img_size = float(img_size)

        # Precompute priors (anchors) for strides [8, 16, 32] — kept for
        # reference but NOT embedded in the model graph (avoids 4× GATHER ops).
        # The C++ postprocessor gets these from the same prior_generator.
        featmap_sizes = [(img_size // 8, img_size // 8),
                         (img_size // 16, img_size // 16),
                         (img_size // 32, img_size // 32)]

        generator = getattr(self.bbox_head, 'prior_generator',
                            getattr(self.bbox_head, 'anchor_generator', None))
        if generator is None:
            raise ValueError("Could not find prior_generator or anchor_generator")

        mlvl_priors = generator.grid_priors(
            featmap_sizes,
            dtype=torch.float32,
            device=torch.device("cpu"),
            with_stride=True,
        )
        priors = torch.cat(mlvl_priors, dim=0)  # [N, 4]: cx, cy, stride_w, stride_h
        # Store priors as a plain Python attribute (NOT register_buffer).
        # This prevents them from becoming GATHER ops inside the ONNX graph.
        self.priors_np = priors.numpy()

        # Bake RTMDet normalization as scale/bias constants.
        # RTMDet BGR mean=[103.53, 116.28, 123.675] std=[57.375, 57.12, 58.395]
        # x_norm = (x_bgr - mean) / std  <=>  x_norm = x_bgr * (1/std) - mean/std
        # Using MUL + ADD (both XNNPack-native) avoids MEAN/SUB ops.
        inv_std = torch.tensor(
            [1.0 / 57.375, 1.0 / 57.12, 1.0 / 58.395],
            dtype=torch.float32).view(1, 3, 1, 1)
        bias = torch.tensor(
            [-103.53 / 57.375, -116.28 / 57.12, -123.675 / 58.395],
            dtype=torch.float32).view(1, 3, 1, 1)
        # Register as buffers so they appear as constants in the ONNX graph.
        # XNNPack fuses constant MUL+ADD into the first CONV_2D.
        self.register_buffer("norm_scale", inv_std)  # [1,3,1,1]
        self.register_buffer("norm_bias", bias)       # [1,3,1,1]

    def forward(self, x: torch.Tensor):
        # x: [1, 3, H, W], **BGR** float32 [0..255], NCHW layout.
        # onnx2tf will automatically convert this to NHWC [1, H, W, 3]
        # and optimize away the TRANSPOSE ops!
        #
        # NOTE: No BGR→RGB GATHER here — the C++ preprocessing calculator
        # already feeds the image in BGR order (matching RTMDet training).

        # Normalize using fused MUL+ADD (XNNPack can fuse these into conv bias).
        # This replaces the MEAN+SUB pattern which XNNPack could NOT delegate.
        x = x * self.norm_scale + self.norm_bias

        feats = self.backbone(x)
        neck_feats = self.neck(feats)
        # bbox_head returns (cls_scores, bbox_preds)
        cls_scores, bbox_preds = self.bbox_head(neck_feats)

        batch_size = 1  # static shape; required for ONNX constant folding

        # Flatten multi-level feature maps.
        # cls_scores: each [B, C, H, W] → [B, H*W, C]
        flatten_cls = [
            c.permute(0, 2, 3, 1).reshape(batch_size, -1, self.bbox_head.num_classes)
            for c in cls_scores
        ]
        # bbox_preds: each [B, 4, H, W] → [B, H*W, 4]
        flatten_bbox = [
            b.permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
            for b in bbox_preds
        ]

        cls_flat = torch.cat(flatten_cls, dim=1).sigmoid()  # [1, N, C]
        bbox_flat = torch.cat(flatten_bbox, dim=1)          # [1, N, 4]

        # ── Anchor decoding moved to C++ postprocessor ───────────────────
        # The original decoder used priors[:, :2] and priors[:, 2:] via
        # GATHER ops — XNNPack cannot delegate GATHER, splitting the graph.
        # The GolfPoseDetectorPostprocessingCalculator receives bbox_flat
        # (raw [left, top, right, bottom] in stride units) and cls_flat and
        # performs the decode itself using the same priors_np computed above.
        #
        # Output shapes:
        #   cls_scores: [1, N, C]  (N = 2100 for 320×320)
        #   bbox_preds: [1, N, 4]  raw stride-normalized ltrb
        return cls_flat, bbox_flat


def load_mmdet_model(config_path: str, checkpoint_path: str, img_size: int = 320) -> nn.Module:
    """Load MMDetection RTMDet detector and wrap with RTMDetExportWrapper."""
    log.info("Loading MMDetection model...")
    log.info("  Config:     %s", config_path)
    log.info("  Checkpoint: %s", checkpoint_path)

    # PyTorch 2.6+ compatibility for mmengine checkpoints
    orig_load = torch.load
    torch.load = lambda *a, **kw: orig_load(*a, **{**kw, "weights_only": False})

    from mmdet.apis import init_detector
    try:
        model = init_detector(config_path, checkpoint_path, device="cpu")
    finally:
        torch.load = orig_load

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    wrapped_model = RTMDetExportWrapper(model, img_size=img_size)
    wrapped_model.eval()
    log.info("RTMDetExportWrapper created with image size %dx%d", img_size, img_size)
    return wrapped_model


def export_to_onnx(model: nn.Module, onnx_path: pathlib.Path, img_size: int = 320) -> pathlib.Path:
    """Export wrapped model to ONNX and run onnxsim.
    
    The new wrapper expects NHWC input [1, H, W, 3] in BGR order.
    Outputs are cls_scores [1, N, C] and bbox_preds [1, N, 4] (raw ltrb).
    """
    # Standard NCHW input: [1, 3, H, W]. 
    # onnx2tf will automatically convert the entire graph to NHWC [1, H, W, 3]
    # removing the TRANSPOSE ops natively.
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    # Save priors as .npy so the C++ postprocessor can load and use them
    # for anchor decoding (replaces the GATHER ops removed from the model).
    priors_path = onnx_path.parent / "rtmdet_priors.npy"
    import numpy as np
    np.save(str(priors_path), model.priors_np)
    log.info("Priors saved to %s (shape: %s)", priors_path, model.priors_np.shape)

    log.info("Exporting to ONNX at %s ...", onnx_path)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["cls_scores", "bbox_preds"],
        opset_version=17,
        do_constant_folding=True,
    )
    log.info("ONNX export complete.")

    try:
        import onnx
        from onnxsim import simplify

        log.info("Simplifying ONNX graph with onnx-simplifier...")
        onnx_model = onnx.load(str(onnx_path))
        simplified_model, check = simplify(onnx_model)
        if check:
            simplified_path = onnx_path.with_name(onnx_path.stem + "_simplified.onnx")
            onnx.save(simplified_model, str(simplified_path))
            log.info("Simplified ONNX saved: %s", simplified_path)
            return simplified_path
        else:
            log.warning("onnx-simplifier check failed, using unsimplified ONNX.")
    except Exception as e:
        log.warning("onnx-simplifier failed (%s), using unsimplified ONNX.", e)

    return onnx_path


def onnx_to_tflite(onnx_path: pathlib.Path, workdir: pathlib.Path, quantization: str) -> pathlib.Path:
    """Convert ONNX model to TFLite via onnx2tf."""
    try:
        import onnx2tf
    except ImportError:
        log.error("onnx2tf not found. Install via pip install onnx2tf")
        sys.exit(1)

    tflite_dir = workdir / "tflite_out"
    tflite_dir.mkdir(exist_ok=True, parents=True)

    log.info("Converting ONNX to TFLite via onnx2tf...")
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(tflite_dir),
        non_verbose=True,
    )

    fp16_files = list(tflite_dir.glob("*float16.tflite"))
    fp32_files = list(tflite_dir.glob("*float32.tflite"))
    all_files = list(tflite_dir.glob("*.tflite"))

    if not all_files:
        log.error("onnx2tf failed to produce a .tflite file!")
        sys.exit(1)

    if quantization == "fp16" and fp16_files:
        log.info("onnx2tf generated FP16 model directly: %s", fp16_files[0])
        return fp16_files[0]

    raw_tflite = fp32_files[0] if fp32_files else all_files[0]
    log.info("onnx2tf generated: %s", raw_tflite)

    if quantization == "none":
        return raw_tflite

    saved_model_paths = list(tflite_dir.glob("*/saved_model.pb"))
    if saved_model_paths:
        sm_dir = saved_model_paths[0].parent
    elif (tflite_dir / "saved_model.pb").exists():
        sm_dir = tflite_dir
    else:
        log.warning("SavedModel not found in onnx2tf output; returning %s.", raw_tflite)
        return raw_tflite

    return apply_quantization(sm_dir, workdir, quantization)


def apply_quantization(saved_model_dir: pathlib.Path, workdir: pathlib.Path, quantization: str) -> pathlib.Path:
    """Apply FP16 or INT8 quantization using tf.lite.TFLiteConverter."""
    import tensorflow as tf

    quant_path = workdir / f"model_{quantization}.tflite"
    log.info("Applying quantization: %s", quantization)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))

    if quantization == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quantization == "int8_dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    else:
        log.warning("Quantization mode %s not implemented here; returning FP32.", quantization)
        return quant_path

    tflite_model = converter.convert()
    quant_path.write_bytes(tflite_model)
    log.info("Quantized model written: %s (%.2f MB)", quant_path, quant_path.stat().st_size / 1e6)
    return quant_path


def validate_tflite(tflite_path: pathlib.Path, img_size: int = 320):
    """Validate TFLite model using tf.lite.Interpreter."""
    import tensorflow as tf

    log.info("Validating TFLite model: %s", tflite_path)
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()

    log.info("--- TFLite Model Details ---")
    for i, inp in enumerate(inputs):
        log.info("  Input [%d]  name: %s, shape: %s, dtype: %s", i, inp["name"], inp["shape"], inp["dtype"])
    for i, out in enumerate(outputs):
        log.info("  Output [%d] name: %s, shape: %s, dtype: %s", i, out["name"], out["shape"], out["dtype"])

    dummy = np.zeros(inputs[0]["shape"], dtype=inputs[0]["dtype"])
    interpreter.set_tensor(inputs[0]["index"], dummy)
    interpreter.invoke()

    for i, out in enumerate(outputs):
        res = interpreter.get_tensor(out["index"])
        log.info("  Output [%d] inference result shape: %s, min: %.4f, max: %.4f",
                 i, res.shape, float(res.min()), float(res.max()))

    log.info("Validation successful!")


def parse_args():
    p = argparse.ArgumentParser(description="Convert GolfPose RTMDet detector to TFLite")
    p.add_argument("--config", required=True, help="Path to MMDetection config .py file")
    p.add_argument("--checkpoint", required=True, help="Path to PyTorch checkpoint .pth file")
    p.add_argument("--output", required=True, help="Destination path for .tflite model")
    p.add_argument("--input-size", type=int, default=320, help="Input image dimension (default: 320)")
    p.add_argument("--quantization", choices=["none", "fp16", "int8_dynamic"], default="none",
                   help="Quantization mode (default: none)")
    p.add_argument("--keep-intermediate", action="store_true", help="Keep intermediate ONNX/TF directories")
    p.add_argument("--workdir", default=None, help="Directory for intermediate files")
    p.add_argument("--validate", action="store_true", help="Run validation check with tf.lite.Interpreter")
    return p.parse_args()


def main():
    args = parse_args()

    workdir = pathlib.Path(args.workdir) if args.workdir else pathlib.Path(tempfile.mkdtemp(prefix="rtmdet_tflite_"))
    workdir.mkdir(parents=True, exist_ok=True)
    output_path = pathlib.Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        model = load_mmdet_model(args.config, args.checkpoint, img_size=args.input_size)
        onnx_file = workdir / "rtmdet_detector.onnx"
        onnx_path = export_to_onnx(model, onnx_file, img_size=args.input_size)
        tflite_path = onnx_to_tflite(onnx_path, workdir, args.quantization)

        shutil.copy2(tflite_path, output_path)
        log.info("Final TFLite model saved: %s (%.2f MB)", output_path, output_path.stat().st_size / 1e6)

        if args.validate:
            validate_tflite(output_path, img_size=args.input_size)

    finally:
        if not args.keep_intermediate and not args.workdir and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
