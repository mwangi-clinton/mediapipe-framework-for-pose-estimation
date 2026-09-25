#!/usr/bin/env python3
"""
convert_rtmpose_to_tflite.py
============================
Convert a GolfPose RTMPose top-down checkpoint (.pth) to TFLite (.tflite)
for deployment in the MediaPipe top-down graph.

RTMPose architecture
--------------------
  Backbone : CSPNeXt  (or MobileNetV2 for the tiny variant)
  Neck     : FeatureMapProcessor  (optional)
  Head     : RTMCCHead  (SimCC — outputs 1-D location distributions)

Model output after this script
-------------------------------
The exported TFLite model accepts a single NHWC float32 input:
  Input  : [1, H, W, 3]  float32, pixel values in [0, 255] (raw uint8 range)
             (ImageNet normalisation is baked in to avoid doing it in MediaPipe)
  Output : two tensors from SimCC head:
             simcc_x : [1, K, W*simcc_split_ratio]  — x location logits
             simcc_y : [1, K, H*simcc_split_ratio]  — y location logits

Conversion pipeline
-------------------
  .pth  --[mmpose build + torch.onnx.export]-->  .onnx
                                                     |
                                         [onnx-simplifier]
                                                     |
                          [onnx2tf / tf.lite.TFLiteConverter]
                                                     |
                                              .tflite

Usage
-----
  # Activate the venv that has mmpose + onnx2tf installed
  source ~/main-venv/bin/activate

  # Default: FP32, auto-detected 256x192, validate after conversion
  python3 scripts/model_conversion/convert_rtmpose_to_tflite.py \
      --checkpoint ~/model-zoo/golfpose/golfpose_trained/rtmpose_t_256x192/best_coco_AP_epoch_180.pth \
      --output     models/weights/golfpose_rtmpose_t_256x192.tflite \
      --validate

  # Explicit size override (if auto-detection fails)
  python3 scripts/model_conversion/convert_rtmpose_to_tflite.py \
      --checkpoint ~/model-zoo/golfpose/golfpose_trained/rtmpose_t_256x192/best_coco_AP_epoch_180.pth \
      --output     models/weights/golfpose_rtmpose_t_256x192.tflite \
      --input-size 256 192 \
      --validate

  # FP16 quantisation
  python3 scripts/model_conversion/convert_rtmpose_to_tflite.py \
      --checkpoint ~/model-zoo/golfpose/golfpose_trained/rtmpose_t_256x192/best_coco_AP_epoch_180.pth \
      --output     models/weights/golfpose_rtmpose_t_256x192_fp16.tflite \
      --quantization fp16 --validate

Dependencies
------------
  pip install torch mmpose mmengine onnx onnxsim onnx2tf tensorflow numpy pillow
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
log = logging.getLogger("convert_rtmpose")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convert_rtmpose_to_tflite",
        description="Convert a GolfPose RTMPose .pth checkpoint to TFLite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    io = p.add_argument_group("I/O paths")
    io.add_argument(
        "--checkpoint", "-c",
        required=True,
        metavar="PTH",
        help=(
            "Path to the MMPose RTMPose checkpoint (.pth).  "
            "Can be a best_coco_AP_epoch_*.pth or epoch_*.pth file."
        ),
    )
    io.add_argument(
        "--output", "-o",
        required=True,
        metavar="TFLITE",
        help="Destination path for the converted TFLite model (.tflite).",
    )
    io.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep the intermediate ONNX and SavedModel files after conversion.",
    )
    io.add_argument(
        "--workdir",
        metavar="DIR",
        default=None,
        help=(
            "Directory for intermediate files.  "
            "Defaults to a temporary directory removed on exit "
            "(unless --keep-intermediate is set)."
        ),
    )

    shape = p.add_argument_group(
        "Input tensor shape  (auto-detected from checkpoint meta)"
    )
    shape.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help=(
            "Input height and width in pixels (e.g. --input-size 256 192).  "
            "Auto-detected from the checkpoint config when omitted."
        ),
    )

    onnx_grp = p.add_argument_group("ONNX export options")
    onnx_grp.add_argument(
        "--opset",
        type=int,
        default=17,
        metavar="N",
        help="ONNX opset version (default: 17).",
    )
    onnx_grp.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip the onnx-simplifier step.",
    )

    quant = p.add_argument_group("Quantisation")
    quant.add_argument(
        "-q", "--quantization",
        choices=["none", "fp16", "int8_dynamic", "int8_full"],
        default="none",
        help=(
            "Quantisation mode (default: none):\n"
            "  none          -- 32-bit float, no quantisation\n"
            "  fp16          -- 16-bit float weights\n"
            "  int8_dynamic  -- 8-bit dynamic-range quant (no calibration data)\n"
            "  int8_full     -- 8-bit full-integer quant (requires --representative-data)\n"
        ),
    )
    quant.add_argument(
        "--representative-data",
        metavar="DIR",
        default=None,
        help=(
            "Directory of calibration images (.jpg/.png).  "
            "Required for --quantization int8_full."
        ),
    )
    quant.add_argument(
        "--num-calibration-samples",
        type=int,
        default=100,
        metavar="N",
        help="Number of calibration images to use (default: 100).",
    )

    p.add_argument(
        "--validate",
        action="store_true",
        help="Run a dummy inference on the output TFLite model to verify it loads.",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose / debug output.",
    )
    return p

def _parse_input_size_from_cfg(cfg) -> tuple:
    """
    Extract (H, W) from an MMPose config object.

    MMPose codecs store input_size as (W, H) so we swap here.
    Falls back to (256, 192) which is the standard RTMPose-tiny size.
    """
    codec = cfg.get("codec", {})
    if isinstance(codec, (list, tuple)):
        codec = codec[0] if codec else {}
    # MMPose convention: input_size = (W, H)
    wh = codec.get("input_size", (192, 256))
    h, w = int(wh[1]), int(wh[0])
    log.info("Auto-detected input size from checkpoint config: H=%d  W=%d", h, w)
    return h, w

def load_rtmpose_model(ckpt_path: pathlib.Path):
    """
    Build the RTMPose backbone + neck + head from the config embedded in the
    MMPose checkpoint and load the matching weights.

    RTMCCHead uses a SimCC decoder that references dataset-specific parameters
    at training time.  For ONNX export we strip the decoder sub-config (same
    technique used in convert_dekr_to_tflite.py) and build only the layers
    needed for inference.

    Returns
    -------
    model : nn.Module  -- assembled model in eval() mode
    cfg   : mmengine.Config  -- full parsed config
    """
    import torch
    import torch.nn as nn

    try:
        from mmengine.config import Config
        import mmpose.models.data_preprocessors   # noqa: F401
        import mmpose.models.backbones            # noqa: F401
        import mmpose.models.necks                # noqa: F401
        import mmpose.models.heads                # noqa: F401
        from mmpose.registry import MODELS
    except ImportError as exc:
        log.error(
            "Could not import mmpose / mmengine.  "
            "Install with:  pip install mmpose mmengine\n"
            "Error: %s", exc,
        )
        sys.exit(1)

    log.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    if "meta" not in ckpt:
        log.error(
            "Checkpoint does not contain a 'meta' key.  "
            "Ensure you are using a full MMPose training checkpoint "
            "(best_coco_AP_epoch_*.pth or epoch_*.pth), not a bare state dict."
        )
        sys.exit(1)

    cfg_str = ckpt["meta"]["cfg"]
    cfg = Config.fromstring(cfg_str, file_format=".py")
    model_cfg = cfg.model

    log.info("Building backbone: %s", model_cfg.backbone.type)
    backbone = MODELS.build(model_cfg.backbone)

    neck = None
    if hasattr(model_cfg, "neck") and model_cfg.get("neck") is not None:
        log.info("Building neck: %s", model_cfg.neck.type)
        neck = MODELS.build(model_cfg.neck)

    head_cfg = model_cfg.head.copy()
    head_cfg.pop("decoder", None)
    log.info("Building head: %s", head_cfg.type)
    head = MODELS.build(head_cfg)

    class _RTMPoseModel(nn.Module):
        def __init__(self, backbone, neck, head):
            super().__init__()
            self.backbone = backbone
            self.neck = neck
            self.head = head

        def forward(self, x):
            """x : float32 NCHW, already normalised."""
            feats = self.backbone(x)
            if self.neck is not None:
                feats = self.neck(feats)

            return self.head(feats)

    model = _RTMPoseModel(backbone, neck, head)
    model.eval()

    state = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)

    missing_non_decoder = [k for k in missing if "decoder" not in k]
    if missing_non_decoder:
        log.warning(
            "Missing non-decoder keys (%d): %s ...",
            len(missing_non_decoder),
            missing_non_decoder[:5],
        )
    if unexpected:
        log.debug("Unexpected keys (%d): %s ...", len(unexpected), unexpected[:5])

    log.info(
        "Weights loaded -- decoder keys stripped, backbone/neck/head loaded OK."
    )
    return model, cfg



import torch

class RTMPoseExportWrapper(torch.nn.Module):
    """
    Callable wrapper around the RTMPose nn.Module for ONNX export.

    Input  : float32 NCHW [N, 3, H, W]  pixel values in [0, 255]
    Output : (simcc_x, simcc_y) logit tensors from RTMCCHead

    ImageNet normalisation is baked in. We export the ONNX model in NCHW
    format, and rely on onnx2tf to automatically transpose the final TFLite
    model input to NHWC, matching the MediaPipe expected pipeline.
    """

    _MEAN = [123.675, 116.280, 103.530]   # ImageNet mean  (RGB)
    _STD  = [58.395,  57.120,  57.375]    # ImageNet std   (RGB)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(self._MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self._STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x_nchw):
        """
        Parameters
        ----------
        x_nchw : float32 [N, 3, H, W]  pixel values in [0, 255]

        Returns
        -------
        simcc_x : float32 [N, K, W * simcc_split_ratio]
        simcc_y : float32 [N, K, H * simcc_split_ratio]
        """
        x = (x_nchw - self.mean) / self.std        # ImageNet normalise
        with torch.no_grad():
            return self.model(x)


def export_to_onnx(
    wrapper,
    input_h: int,
    input_w: int,
    opset: int,
    workdir: pathlib.Path,
    no_simplify: bool,
    verbose: bool,
) -> pathlib.Path:
    """Export the wrapper to ONNX and optionally simplify the graph."""
    import torch

    onnx_path       = workdir / "model.onnx"
    simplified_path = workdir / "model_simplified.onnx"

    dummy = torch.zeros(1, 3, input_h, input_w, dtype=torch.float32)
    log.info(
        "Exporting to ONNX -- input shape: [1, 3, %d, %d]  (NCHW)",
        input_h, input_w,
    )

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["simcc_x", "simcc_y"],
        do_constant_folding=True,
        verbose=verbose,
    )
    log.info("ONNX export complete: %s", onnx_path)

    if no_simplify:
        return onnx_path

    try:
        import onnx
        from onnxsim import simplify

        log.info("Simplifying ONNX graph ...")
        model_onnx = onnx.load(str(onnx_path))
        model_simplified, check = simplify(model_onnx)
        if not check:
            log.warning("onnx-simplifier check failed -- using unsimplified model.")
            return onnx_path
        onnx.save(model_simplified, str(simplified_path))
        log.info("Simplified ONNX saved: %s", simplified_path)
        return simplified_path
    except ImportError:
        log.warning(
            "onnxsim not installed -- skipping simplification.  "
            "Install with:  pip install onnxsim"
        )
        return onnx_path


def onnx_to_tflite(
    onnx_path: pathlib.Path,
    args,
    workdir: pathlib.Path,
) -> pathlib.Path:
    """
    Convert ONNX -> TFLite using onnx2tf.

    onnx2tf automatically handles the NCHW<->NHWC layout transposition and
    produces a flat .tflite file alongside a TF SavedModel in the output dir.
    """
    try:
        import onnx2tf  # noqa: F401
    except ImportError:
        log.error(
            "onnx2tf is not installed.  "
            "Install with:  pip install onnx2tf tensorflow"
        )
        sys.exit(1)

    tflite_dir = workdir / "tflite_out"
    tflite_dir.mkdir(exist_ok=True)

    log.info("Converting ONNX -> TFLite via onnx2tf ...")
    import onnx2tf

    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(tflite_dir),
        non_verbose=not args.verbose,
    )

    tflite_files = list(tflite_dir.glob("*.tflite"))
    if not tflite_files:
        log.error(
            "onnx2tf did not produce a .tflite file in %s.  "
            "Check the conversion log for errors.",
            tflite_dir,
        )
        sys.exit(1)

    raw_tflite = tflite_files[0]
    log.info("onnx2tf produced: %s", raw_tflite)

    if args.quantization == "none":
        return raw_tflite

    # Locate the SavedModel directory for quantisation
    saved_model_paths = list(tflite_dir.glob("*/saved_model.pb"))
    if saved_model_paths:
        sm_dir = saved_model_paths[0].parent
    elif (tflite_dir / "saved_model.pb").exists():
        sm_dir = tflite_dir
    else:
        log.warning(
            "SavedModel not found in onnx2tf output -- "
            "returning raw FP32 TFLite, skipping quantisation."
        )
        return raw_tflite

    return _apply_quantization(sm_dir, args, workdir)


def _apply_quantization(
    savedmodel_dir: pathlib.Path,
    args,
    workdir: pathlib.Path,
) -> pathlib.Path:
    """Apply FP16 / INT8 quantisation using tf.lite.TFLiteConverter."""
    import tensorflow as tf

    quantized_tflite = workdir / f"model_{args.quantization}.tflite"
    log.info("Applying quantisation: %s", args.quantization)

    converter = tf.lite.TFLiteConverter.from_saved_model(str(savedmodel_dir))

    if args.quantization == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    elif args.quantization == "int8_dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    elif args.quantization == "int8_full":
        if not args.representative_data:
            log.error(
                "--quantization int8_full requires --representative-data "
                "(a directory of calibration images)."
            )
            sys.exit(1)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = _make_representative_dataset(args)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type  = tf.int8
        converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    quantized_tflite.write_bytes(tflite_model)
    log.info(
        "Quantised TFLite saved: %s  (%.2f MB)",
        quantized_tflite,
        quantized_tflite.stat().st_size / 1e6,
    )
    return quantized_tflite


def _make_representative_dataset(args):
    """Yield NHWC float32 [0,255] calibration batches from an image directory."""
    from PIL import Image

    image_dir = pathlib.Path(args.representative_data)
    h, w      = args._input_h, args._input_w
    exts      = {".jpg", ".jpeg", ".png", ".bmp"}
    paths     = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
    paths     = paths[: args.num_calibration_samples]

    if not paths:
        log.error("No images found in --representative-data: %s", image_dir)
        sys.exit(1)

    log.info("Using %d calibration images from: %s", len(paths), image_dir)

    def generator():
        for img_path in paths:
            img = Image.open(img_path).convert("RGB").resize((w, h))
            arr = np.array(img, dtype=np.float32)    # [H, W, 3]  in [0, 255]
            arr = np.expand_dims(arr, axis=0)         # [1, H, W, 3]
            yield [arr]

    return generator

def validate_tflite(tflite_path: pathlib.Path, input_h: int, input_w: int):
    """Run a dummy inference on the TFLite model to confirm it loads correctly."""
    import tensorflow as tf

    log.info("Validating TFLite model ...")
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()

    in_details  = interp.get_input_details()
    out_details = interp.get_output_details()

    for d in in_details:
        log.info("  Input  : name=%-30s  shape=%s  dtype=%s",
                 d["name"], d["shape"], d["dtype"])
    for d in out_details:
        log.info("  Output : name=%-30s  shape=%s  dtype=%s",
                 d["name"], d["shape"], d["dtype"])

    dtype = in_details[0]["dtype"]
    shape = in_details[0]["shape"]
    dummy = np.zeros(shape, dtype=dtype)
    interp.set_tensor(in_details[0]["index"], dummy)
    interp.invoke()

    for d in out_details:
        out = interp.get_tensor(d["index"])
        log.info("  Output %-30s -> shape %s", d["name"], out.shape)

    log.info("Validation OK")

def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.verbose:
        log.setLevel(logging.DEBUG)

    ckpt_path   = pathlib.Path(args.checkpoint).expanduser().resolve()
    output_path = pathlib.Path(args.output).expanduser().resolve()

    if not ckpt_path.exists():
        log.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Working directory
    cleanup = False
    if args.workdir:
        workdir = pathlib.Path(args.workdir).expanduser().resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="rtmpose2tflite_"))
        cleanup = not args.keep_intermediate

    log.debug("Working directory: %s", workdir)

    try:
        # 1. Load model
        model, cfg = load_rtmpose_model(ckpt_path)

        # 2. Resolve input size
        if args.input_size:
            input_h, input_w = args.input_size
            log.info(
                "Using user-specified input size: H=%d  W=%d", input_h, input_w
            )
        else:
            input_h, input_w = _parse_input_size_from_cfg(cfg)

        # Stash for calibration dataset generator
        args._input_h = input_h
        args._input_w = input_w

        # 3. Wrap for ONNX export
        wrapper = RTMPoseExportWrapper(model)

        # 4. Export to ONNX
        onnx_path = export_to_onnx(
            wrapper,
            input_h=input_h,
            input_w=input_w,
            opset=args.opset,
            workdir=workdir,
            no_simplify=args.no_simplify,
            verbose=args.verbose,
        )

        # 5. Convert to TFLite
        tflite_path = onnx_to_tflite(onnx_path, args, workdir)

        # 6. Copy to final destination
        shutil.copy2(tflite_path, output_path)
        size_mb = output_path.stat().st_size / 1e6
        log.info(
            "TFLite model written to: %s  (%.2f MB)", output_path, size_mb
        )

        # 7. Optional validation
        if args.validate:
            validate_tflite(output_path, input_h, input_w)

        if args.keep_intermediate:
            log.info("Intermediate files kept at: %s", workdir)

    finally:
        if cleanup and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
            log.debug("Cleaned up working directory: %s", workdir)

    log.info("Done.")


if __name__ == "__main__":
    main()
