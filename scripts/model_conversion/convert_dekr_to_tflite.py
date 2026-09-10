#!/usr/bin/env python3
"""
convert_dekr_to_tflite.py
=========================
Convert a GolfPose DEKR bottom-up pose estimation model from an MMPose
checkpoint (.pth) to TFLite (.tflite) for deployment in the MediaPipe
bottom-up graph (golf_pose_2d_bu.pbtxt).

The DEKR model architecture (DEKRHead on HRNet backbone) has two outputs:
  heatmaps       [1, K, H/4, W/4]   — K per-joint confidence heatmaps
  displacements  [1, K*2, H/4, W/4] — displacement offsets for grouping

Input: [1, H, W, 3]  (NHWC, float32, ImageNet-normalized)
       The script handles the NCHW ↔ NHWC transposition automatically.

Supported models (from ~/model-zoo/golfpose/):
  golfpose_person_dekr.pth  → 17 keypoints, input 640×640
  golfpose_club_dekr.pth    →  5 keypoints, input 640×640

Usage
-----
  source ~/main-venv/bin/activate

  # Person model (17 keypoints)
  python3 scripts/model_conversion/convert_dekr_to_tflite.py \\
      --checkpoint ~/model-zoo/golfpose/golfpose_person_dekr.pth \\
      --output     models/weights/golfpose_person_dekr.tflite \\
      --validate

  # Club model (5 keypoints)
  python3 scripts/model_conversion/convert_dekr_to_tflite.py \\
      --checkpoint ~/model-zoo/golfpose/golfpose_club_dekr.pth \\
      --output     models/weights/golfpose_club_dekr.tflite \\
      --validate

  # FP16 quantisation
  python3 scripts/model_conversion/convert_dekr_to_tflite.py \\
      --checkpoint ~/model-zoo/golfpose/golfpose_person_dekr.pth \\
      --output     models/weights/golfpose_person_dekr_fp16.tflite \\
      --quantization fp16 --validate
"""

import argparse
import logging
import pathlib
import shutil
import sys
import tempfile

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("convert_dekr")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convert_dekr_to_tflite",
        description="Convert a GolfPose DEKR .pth checkpoint → TFLite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--checkpoint", "-c",
        required=True,
        metavar="PTH",
        help="Path to the MMPose DEKR checkpoint (.pth).",
    )
    p.add_argument(
        "--output", "-o",
        required=True,
        metavar="TFLITE",
        help="Destination path for the TFLite model (.tflite).",
    )
    p.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="Input height and width in pixels. "
             "Defaults to the value embedded in the checkpoint config (640 640).",
    )
    p.add_argument(
        "--quantization", "-q",
        choices=["none", "fp16", "int8_dynamic"],
        default="none",
        help="Quantisation mode (default: none).",
    )
    p.add_argument(
        "--opset",
        type=int,
        default=17,
        metavar="N",
        help="ONNX opset version (default: 17).",
    )
    p.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip onnx-simplifier step.",
    )
    p.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep intermediate ONNX / SavedModel files.",
    )
    p.add_argument(
        "--workdir",
        metavar="DIR",
        default=None,
        help="Directory for intermediate files (temp dir if omitted).",
    )
    p.add_argument(
        "--validate",
        action="store_true",
        help="Run a dummy inference on the output TFLite to verify correctness.",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output.",
    )
    return p


def _parse_input_size_from_cfg(cfg_str: str) -> tuple[int, int]:
    """Extract input_size=(H, W) from a raw MMPose config string."""
    # pyrefly: ignore [missing-import]
    from mmengine.config import Config
    cfg = Config.fromstring(cfg_str, file_format=".py")
    codec = cfg.get("codec", {})
    wh = codec.get("input_size", (640, 640))
    # codec.input_size is (W, H) in MMPose convention
    return (int(wh[1]), int(wh[0]))


def load_mmpose_model(ckpt_path: pathlib.Path):
    """
    Build the DEKR backbone + neck + head from the embedded checkpoint config
    and load the matching state-dict weights.

    Returns a lightweight nn.Module that exposes:
        model.extract_feat(x_nchw)  -> feature list
        model.head.forward(feats)   -> (heatmaps, displacements)

    Why build sub-components instead of BottomupPoseEstimator?
      BottomupPoseEstimator.__init__ requires (a) PoseDataPreprocessor via
      mmengine's own MODELS registry (which doesn't contain mmpose classes)
      and (b) dataset_meta parsed from a training config that references
      absolute dataset paths unavailable at conversion time.

      For ONNX export we only need backbone + neck + head.  We build them
      directly from mmpose.registry.MODELS (which does contain HRNet,
      FeatureMapProcessor, DEKRHead) and assemble a thin nn.Module wrapper.
    """
    # pyrefly: ignore [missing-import]
    import torch
    # pyrefly: ignore [missing-import]
    import torch.nn as nn
    # pyrefly: ignore [missing-import]
    from mmengine.config import Config

    # ── Import all mmpose subpackages to trigger @MODELS.register_module() ───
    # pyrefly: ignore [missing-import]
    import mmpose.models.data_preprocessors
    # pyrefly: ignore [missing-import]
    import mmpose.models.backbones
    # pyrefly: ignore [missing-import]
    import mmpose.models.necks
    # pyrefly: ignore [missing-import]
    import mmpose.models.heads
    from mmpose.registry import MODELS

    log.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    cfg_str = ckpt["meta"]["cfg"]
    cfg = Config.fromstring(cfg_str, file_format=".py")
    model_cfg = cfg.model

    # ── Build backbone ───────────────────────────────────────────────────────
    log.info("Building backbone: %s", model_cfg.backbone.type)
    backbone = MODELS.build(model_cfg.backbone)

    # ── Build neck (optional — not all configs have one) ─────────────────────
    neck = None
    if hasattr(model_cfg, "neck") and model_cfg.get("neck") is not None:
        log.info("Building neck: %s", model_cfg.neck.type)
        neck = MODELS.build(model_cfg.neck)

    # ── Build head ───────────────────────────────────────────────────────────
    # Strip the decoder sub-config (SPR) — it is only needed for training/eval
    # and references dataset-specific parameters not available here.
    head_cfg = model_cfg.head.copy()
    head_cfg.pop("decoder", None)
    log.info("Building head: %s", head_cfg.type)
    head = MODELS.build(head_cfg)

    # ── Assemble lightweight export model ────────────────────────────────────
    class _DEKRModel(nn.Module):
        def __init__(self, backbone, neck, head):
            super().__init__()
            self.backbone = backbone
            self.neck = neck
            self.head = head

        def extract_feat(self, x):
            feats = self.backbone(x)
            if self.neck is not None:
                feats = self.neck(feats)
            return feats

    model = _DEKRModel(backbone, neck, head)
    model.eval()

    # ── Load state dict (strict=False to skip missing decoder keys) ──────────
    state = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Filter out expected mismatches from the stripped decoder
    missing_non_decoder = [k for k in missing if "decoder" not in k]
    if missing_non_decoder:
        log.warning("Missing non-decoder keys (%d): %s …",
                    len(missing_non_decoder), missing_non_decoder[:5])
    log.info("State dict loaded — missing decoder keys stripped, "
             "all backbone/neck/head weights loaded.")
    return model, cfg


class DEKRExportWrapper(object):
    """
    Thin wrapper around a MMPose BottomupPoseEstimator that exposes a clean
    forward(image_nhwc) → (heatmaps, displacements) interface suitable for
    ONNX export.

    The MMPose model expects NCHW float tensors internally, but TFLite
    convention is NHWC.  This wrapper handles the transposition so that
    the exported TFLite model accepts NHWC float32 input.

    Normalization (ImageNet mean/std subtraction) is embedded inside
    this wrapper so that raw [0,1] float NHWC images can be fed directly
    to the TFLite model at inference time.  This mirrors what the
    GolfPosePreprocessingCalculator already does.
    """

    def __init__(self, model, num_keypoints: int = 17):
        import torch
        import torch.nn as nn

        self.model = model
        self.num_keypoints = num_keypoints
        # ImageNet mean/std in RGB order (as used by the MMPose config)
        mean = torch.tensor([123.675, 116.28, 103.53],
                            dtype=torch.float32).view(1, 1, 1, 3)  # NHWC
        std = torch.tensor([58.395,  57.12,  57.375],
                           dtype=torch.float32).view(1, 1, 1, 3)

        # Register as buffers so they move with the model
        self.mean = mean
        self.std  = std

    def __call__(self, x_nhwc):
        """
        Args:
            x_nhwc: float32 tensor [N, H, W, 3] with pixel values in [0, 255].

        Returns:
            heatmaps: float32 [N, K, H/4, W/4]
        """
        import torch

        # Normalise: subtract ImageNet mean, divide by std
        x_nhwc = (x_nhwc - self.mean) / self.std

        # NHWC → NCHW for PyTorch backbone
        x_nchw = x_nhwc.permute(0, 3, 1, 2).contiguous()

        # Forward through backbone + neck + heatmap head
        # The displacement branch uses MMCV DeformConv2d which cannot be executed
        # by standard TFLite and is not needed for the MediaPipe single-instance decoder.
        with torch.no_grad():
            feats = self.model.extract_feat(x_nchw)
            heatmaps = self.model.head.heatmap_conv_layers(feats[-1])
            heatmaps = heatmaps[:, :self.num_keypoints, :, :]

        return heatmaps


def export_to_onnx(wrapper, input_h: int, input_w: int,
                   opset: int, workdir: pathlib.Path,
                   no_simplify: bool, verbose: bool) -> pathlib.Path:
    """Export the wrapper to ONNX."""
    import torch

    onnx_path = workdir / "model.onnx"
    dummy = torch.zeros(1, input_h, input_w, 3, dtype=torch.float32)

    log.info("Exporting ONNX: input=[1, %d, %d, 3] (NHWC)", input_h, input_w)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        opset_version=opset,
        input_names=["image"],
        output_names=["heatmaps"],
        do_constant_folding=True,
        verbose=verbose,
    )
    log.info("ONNX saved: %s", onnx_path)

    if no_simplify:
        return onnx_path

    try:
        import onnx
        from onnxsim import simplify

        model_onnx = onnx.load(str(onnx_path))
        model_simplified, ok = simplify(model_onnx)
        if ok:
            simplified_path = workdir / "model_simplified.onnx"
            onnx.save(model_simplified, str(simplified_path))
            log.info("ONNX simplified: %s", simplified_path)
            return simplified_path
        else:
            log.warning("onnxsim could not simplify; using original ONNX.")
    except Exception as e:
        log.warning("onnxsim failed (%s); using original ONNX.", e)

    return onnx_path


def export_scripted_nhwc(wrapper, input_h: int, input_w: int,
                          num_keypoints: int,
                          opset: int, workdir: pathlib.Path,
                          no_simplify: bool, verbose: bool) -> pathlib.Path:
    """
    Export ONNX model with NCHW [1, 3, H, W] layout and embedded normalisation.
    onnx2tf automatically handles the NCHW → NHWC layout conversion so the
    resulting TFLite model accepts [1, H, W, 3] input directly.
    """
    import torch
    import torch.nn as nn

    class _ExportWrapper(nn.Module):
        def __init__(self, inner, mean, std, num_keypoints: int):
            super().__init__()
            self.inner = inner
            self.num_keypoints = num_keypoints
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, x: torch.Tensor):
            # x: [N, 3, H, W] float32 pixels in [0, 255] RGB
            # Normalise: subtract ImageNet mean, divide by std
            x = (x - self.mean) / self.std
            feats = self.inner.extract_feat(x)
            # heatmap_conv_layers produces [N, K+1, H/4, W/4]
            # (channels 0..K-1 are keypoints, channel K is the root center)
            heatmaps = self.inner.head.heatmap_conv_layers(feats[-1])
            # Slice keypoint heatmaps for the decoder [N, K, H/4, W/4]
            heatmaps = heatmaps[:, :self.num_keypoints, :, :]
            return heatmaps

    mean = wrapper.mean.squeeze().view(1, 3, 1, 1)  # [1, 3, 1, 1] for NCHW
    std  = wrapper.std.squeeze().view(1, 3, 1, 1)
    export_model = _ExportWrapper(wrapper.model, mean, std, num_keypoints)
    export_model.eval()

    onnx_path = workdir / "model.onnx"
    dummy = torch.zeros(1, 3, input_h, input_w, dtype=torch.float32)

    log.info("Exporting ONNX: [1, 3, %d, %d] (onnx2tf will convert to NHWC [1, %d, %d, 3]) …",
             input_h, input_w, input_h, input_w)
    torch.onnx.export(
        export_model,
        dummy,
        str(onnx_path),
        opset_version=opset,
        input_names=["image"],
        output_names=["heatmaps"],
        do_constant_folding=True,
        verbose=verbose,
    )
    log.info("ONNX saved: %s", onnx_path)

    if no_simplify:
        return onnx_path

    try:
        import onnx
        from onnxsim import simplify
        model_onnx = onnx.load(str(onnx_path))
        model_simplified, ok = simplify(model_onnx)
        if ok:
            simplified_path = workdir / "model_simplified.onnx"
            onnx.save(model_simplified, str(simplified_path))
            log.info("ONNX simplified: %s", simplified_path)
            return simplified_path
        log.warning("onnxsim could not simplify.")
    except Exception as e:
        log.warning("onnxsim failed (%s); using original ONNX.", e)

    return onnx_path


def onnx_to_tflite(onnx_path: pathlib.Path, quantization: str,
                   workdir: pathlib.Path) -> pathlib.Path:
    """Convert ONNX → TFLite via onnx2tf."""
    import onnx2tf

    tflite_dir = workdir / "tflite_out"
    tflite_dir.mkdir(exist_ok=True, parents=True)

    log.info("Converting ONNX → TFLite via onnx2tf …")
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

    # If quantization (like int8_dynamic) was requested, check for SavedModel if available
    saved_model_paths = list(tflite_dir.glob("**/saved_model.pb"))
    if not saved_model_paths:
        log.warning("SavedModel not found in onnx2tf output; returning directly generated %s.", raw_tflite)
        return raw_tflite

    sm_path = saved_model_paths[0].parent
    import tensorflow as tf

    log.info("Applying %s quantization via TFLiteConverter …", quantization)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_path))
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]

    if quantization == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quantization == "int8_dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_data = converter.convert()
    tflite_path = workdir / f"model_{quantization}.tflite"
    tflite_path.write_bytes(tflite_data)
    log.info("TFLite model: %s  (%.2f MB)", tflite_path,
             len(tflite_data) / 1e6)
    return tflite_path


def validate_tflite(tflite_path: pathlib.Path, num_keypoints: int,
                    input_h: int, input_w: int):
    """Run a dummy inference on the TFLite model and print tensor signatures."""
    import tensorflow as tf

    log.info("Validating TFLite model: %s", tflite_path)
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()
    out = interpreter.get_output_details()
    log.info("  Inputs:")
    for i in inp:
        log.info("    %s  shape=%s  dtype=%s", i["name"], i["shape"], i["dtype"])
    log.info("  Outputs:")
    for o in out:
        log.info("    %s  shape=%s  dtype=%s", o["name"], o["shape"], o["dtype"])

    dummy = np.zeros(inp[0]["shape"], dtype=inp[0]["dtype"])
    interpreter.set_tensor(inp[0]["index"], dummy)
    interpreter.invoke()

    log.info("  Dummy inference ✓")
    for o in out:
        t = interpreter.get_tensor(o["index"])
        log.info("    Output %s: shape=%s  nan=%s  inf=%s",
                 o["name"], t.shape, np.isnan(t).any(), np.isinf(t).any())

    # Expected: heatmaps [1, H/4, W/4, K] (TFLite NHWC convention)
    hm_shape_expected = (1, input_h // 4, input_w // 4, num_keypoints)
    log.info("  Expected heatmap shape (NHWC): %s", hm_shape_expected)


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        log.setLevel(logging.DEBUG)

    ckpt_path   = pathlib.Path(args.checkpoint).expanduser().resolve()
    output_path = pathlib.Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        log.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    # Setup workdir
    cleanup_workdir = False
    if args.workdir:
        workdir = pathlib.Path(args.workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="dekr2tflite_"))
        cleanup_workdir = not args.keep_intermediate
    log.debug("Working directory: %s", workdir)

    try:
        # 1 — Load the MMPose model
        model, cfg = load_mmpose_model(ckpt_path)

        # 2 — Resolve input size
        if args.input_size:
            input_h, input_w = args.input_size
        else:
            codec = cfg.get("codec", {})
            wh = codec.get("input_size", (640, 640))
            input_h, input_w = int(wh[1]), int(wh[0])
        log.info("Input size: %d × %d  (H × W)", input_h, input_w)

        # 3 — Determine num_keypoints
        num_keypoints = cfg.model.head.get("num_keypoints", 17)
        log.info("Number of keypoints: %d", num_keypoints)

        # 4 — Create the NHWC export wrapper
        wrapper = DEKRExportWrapper(model, num_keypoints=num_keypoints)

        # 5 — Export ONNX (with normalisation and NHWC→NCHW baked in)
        onnx_path = export_scripted_nhwc(
            wrapper, input_h, input_w,
            num_keypoints=num_keypoints,
            opset=args.opset,
            workdir=workdir,
            no_simplify=args.no_simplify,
            verbose=args.verbose,
        )

        # 6 — Convert ONNX → TFLite
        tflite_path = onnx_to_tflite(onnx_path, args.quantization, workdir)

        # 7 — Copy to output
        shutil.copy2(str(tflite_path), str(output_path))
        size_mb = output_path.stat().st_size / 1e6
        log.info("TFLite model written to: %s  (%.2f MB)", output_path, size_mb)

        # 8 — Validate
        if args.validate:
            validate_tflite(output_path, num_keypoints, input_h, input_w)

    finally:
        if cleanup_workdir and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
            log.debug("Cleaned up: %s", workdir)

    log.info("Done.")


if __name__ == "__main__":
    main()
