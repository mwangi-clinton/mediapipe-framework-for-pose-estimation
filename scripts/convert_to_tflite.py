#!/usr/bin/env python3
"""
convert_to_tflite.py
====================
Convert a PyTorch pose-estimation model (.pth) to TFLite (.tflite) for use
with MediaPipe.

Conversion pipeline
-------------------
  .pth  ──[torch.onnx.export]──►  .onnx
                                     │
                         [onnx-simplifier]
                                     │
               [onnx2tf / tf.lite.TFLiteConverter]
                                     │
                              .tflite  ◄──────────

Input tensor layout
-------------------
  PyTorch  : [N, C, H, W]  (NCHW — channel-first)
  TFLite   : [N, H, W, C]  (NHWC — channel-last)
  onnx2tf handles the layout transposition automatically.

Usage examples
--------------
  # FP32 (default)
  python scripts/convert_to_tflite.py \\
      --input  models/pose_model.pth \\
      --output models/pose_model.tflite \\
      --height 256 --width 256

  # FP16 quantisation
  python scripts/convert_to_tflite.py \\
      --input  models/pose_model.pth \\
      --output models/pose_model_fp16.tflite \\
      --height 256 --width 256 \\
      --quantization fp16

  # INT8 dynamic-range quantisation
  python scripts/convert_to_tflite.py \\
      --input  models/pose_model.pth \\
      --output models/pose_model_int8.tflite \\
      --height 256 --width 256 \\
      --quantization int8_dynamic

  # INT8 full-integer quantisation (needs representative images)
  python scripts/convert_to_tflite.py \\
      --input  models/pose_model.pth \\
      --output models/pose_model_int8_full.tflite \\
      --height 256 --width 256 \\
      --quantization int8_full \\
      --representative-data /path/to/calibration/images/

  # State-dict checkpoint (supply model module + class)
  python scripts/convert_to_tflite.py \\
      --input  models/pose_state_dict.pth \\
      --output models/pose_model.tflite \\
      --height 256 --width 256 \\
      --model-module custom.models.pose_net \\
      --model-class  PoseNet

Dependencies (install into your venv)
--------------------------------------
  pip install torch torchvision onnx onnxsim onnx2tf tensorflow numpy pillow
"""

import argparse
import importlib
import logging
import os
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
log = logging.getLogger("convert_to_tflite")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convert_to_tflite",
        description="Convert a PyTorch pose-estimation model (.pth) → TFLite (.tflite).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    io = p.add_argument_group("I/O paths")
    io.add_argument(
        "-i", "--input",
        required=True,
        metavar="PTH",
        help="Path to the PyTorch model file (.pth). "
             "Can be a full model (torch.save(model, …)) or a state dict.",
    )
    io.add_argument(
        "-o", "--output",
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
        help="Directory for intermediate files. "
             "Defaults to a temporary directory that is removed on exit "
             "(unless --keep-intermediate is set).",
    )

    tensor = p.add_argument_group("Input tensor shape  [N, C, H, W]")
    tensor.add_argument(
        "-H", "--height",
        type=int,
        required=True,
        metavar="PIXELS",
        help="Input image height in pixels.",
    )
    tensor.add_argument(
        "-W", "--width",
        type=int,
        required=True,
        metavar="PIXELS",
        help="Input image width in pixels.",
    )
    tensor.add_argument(
        "-c", "--channels",
        type=int,
        default=3,
        metavar="C",
        help="Number of input channels (default: 3 for RGB).",
    )
    tensor.add_argument(
        "-b", "--batch-size",
        type=int,
        default=1,
        metavar="N",
        help="Batch size used for the ONNX dummy input (default: 1).",
    )

    model_grp = p.add_argument_group(
        "Model loading  (required when --input is a state-dict checkpoint)"
    )
    model_grp.add_argument(
        "--arch",
        metavar="PY_FILE",
        default=None,
        help="Path to the architecture spec file (e.g. models/archs/efficientnet_b3.py). "
             "The file must expose a build_model() function that returns an un-loaded model. "
             "If omitted, the script tries to auto-discover "
             "models/archs/<weight-stem>.py from the --input filename.",
    )
    model_grp.add_argument(
        "--model-module",
        metavar="MODULE",
        default=None,
        help="[Legacy] Python module path containing the model class, "
             'e.g. "custom.models.pose_net". '
             "Use --arch instead when working with models/archs/.",
    )
    model_grp.add_argument(
        "--model-class",
        metavar="CLASS",
        default=None,
        help="[Legacy] Class name inside --model-module.",
    )
    model_grp.add_argument(
        "--model-kwargs",
        metavar="JSON",
        default="{}",
        help="[Legacy] JSON kwargs passed to the model constructor. "
             'e.g. \'{"num_keypoints": 17}\'.',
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
    onnx_grp.add_argument(
        "--dynamic-axes",
        action="store_true",
        help="Export ONNX with dynamic batch/spatial axes (useful for variable-size input).",
    )

    quant = p.add_argument_group("Quantisation")
    quant.add_argument(
        "-q", "--quantization",
        choices=["none", "fp16", "int8_dynamic", "int8_full"],
        default="none",
        help=(
            "Quantisation mode (default: none):\n"
            "  none          — 32-bit float, no quantisation\n"
            "  fp16          — 16-bit float weights (smaller model, same HW support)\n"
            "  int8_dynamic  — 8-bit dynamic-range quant (fast, no calibration data)\n"
            "  int8_full     — 8-bit full-integer quant (fastest on MCU/TPU, "
            "requires --representative-data)\n"
        ),
    )
    quant.add_argument(
        "--representative-data",
        metavar="DIR",
        default=None,
        help="Directory of representative calibration images (.jpg/.png). "
             "Required for --quantization int8_full.",
    )
    quant.add_argument(
        "--num-calibration-samples",
        type=int,
        default=100,
        metavar="N",
        help="Number of images to use from --representative-data (default: 100).",
    )


    p.add_argument(
        "--validate",
        action="store_true",
        help="Run a dummy inference on the output TFLite model to verify it loads correctly.",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose / debug output.",
    )

    return p


def _add_repo_root_to_path():
    """Add the repository root to sys.path so package imports work."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _load_via_arch_spec(pth_path: pathlib.Path, arch_path: pathlib.Path):
    """
    Load a model using an architecture spec file.

    The spec file must expose a ``build_model()`` function that returns an
    un-weighted model instance.  Weights are then loaded from *pth_path*.

    Args:
        pth_path  : Path to the .pth state-dict file.
        arch_path : Path to the architecture spec .py file.

    Returns:
        Model in eval() mode with weights loaded.
    """
    import torch

    if not arch_path.exists():
        log.error("Architecture spec file not found: %s", arch_path)
        log.error(
            "Create models/archs/<name>.py with a build_model() function, "
            "or use --model-module / --model-class instead."
        )
        sys.exit(1)

    _add_repo_root_to_path()

    # Dynamically load the arch spec file as a module.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_arch_spec", arch_path)
    arch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch_mod)

    if not hasattr(arch_mod, "build_model"):
        log.error(
            "Arch spec file '%s' must define a build_model() function.", arch_path
        )
        sys.exit(1)

    log.info("Building model from arch spec: %s", arch_path)
    model = arch_mod.build_model()

    # Load weights.
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        # Handle common checkpoint wrappers.
        if "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]
    model.load_state_dict(state)
    log.info("Weights loaded from: %s", pth_path)
    return model


def load_pytorch_model(args):
    """Return a PyTorch model in eval mode.

    Resolution order:
      1. Full model (torch.save(model, …)) — no extra args needed.
      2. --arch  → auto or explicit arch spec file  → build_model() + state dict.
      3. --model-module / --model-class  → legacy path.
    """
    import torch

    pth_path = pathlib.Path(args.input).resolve()
    if not pth_path.exists():
        log.error("Input file not found: %s", pth_path)
        sys.exit(1)

    log.info("Loading PyTorch model from: %s", pth_path)

    # ── 1. Try full-model load ──────────────────────────────────────────── #
    try:
        obj = torch.load(pth_path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            raise ValueError("Loaded object is a dict — treating as state dict.")
        log.info("Loaded as a full serialised model: %s", type(obj).__name__)
        obj.eval()
        return obj
    except Exception as full_err:
        log.debug("Full-model load did not succeed (%s). Falling back …", full_err)

    # ── 2. Arch-spec path (preferred for models/ structure) ─────────────── #
    # Resolve arch file: explicit --arch > auto-discover from weight stem.
    if args.arch:
        arch_path = pathlib.Path(args.arch).resolve()
    else:
        # Auto-discover: models/weights/efficientnet_b3.pth
        #              → models/archs/efficientnet_b3.py
        repo_root   = pathlib.Path(__file__).resolve().parents[1]
        weight_stem = pth_path.stem                          # e.g. efficientnet_b3
        arch_path   = repo_root / "models" / "archs" / f"{weight_stem}.py"
        if arch_path.exists():
            log.info("Auto-discovered arch spec: %s", arch_path)
        else:
            arch_path = None

    if arch_path is not None:
        model = _load_via_arch_spec(pth_path, arch_path)
        model.eval()
        return model

    # ── 3. Legacy --model-module / --model-class path ────────────────────── #
    if args.model_module and args.model_class:
        _add_repo_root_to_path()
        import json
        kwargs = json.loads(args.model_kwargs)
        mod = importlib.import_module(args.model_module)
        cls = getattr(mod, args.model_class)
        model = cls(**kwargs)
        state = torch.load(pth_path, map_location="cpu", weights_only=True)
        if "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        log.info("Loaded state dict into %s", args.model_class)
        model.eval()
        return model

    # ── Nothing worked ───────────────────────────────────────────────────── #
    log.error(
        "Cannot load '%s': it appears to be a state dict, but no arch spec "
        "was found or provided.\n"
        "Options:\n"
        "  1. Create  models/archs/%s.py  with a build_model() function  "
        "(auto-discovered by naming convention).\n"
        "  2. Pass    --arch models/archs/<name>.py\n"
        "  3. Pass    --model-module <module> --model-class <Class>",
        pth_path.name, pth_path.stem,
    )
    sys.exit(1)

def export_to_onnx(model, args, workdir: pathlib.Path) -> pathlib.Path:
    """Export the PyTorch model to ONNX and (optionally) simplify it."""
    import torch

    onnx_path = workdir / "model.onnx"
    simplified_path = workdir / "model_simplified.onnx"

    # Dummy input:  [N, C, H, W]  — PyTorch NCHW layout.
    dummy_input = torch.randn(
        args.batch_size, args.channels, args.height, args.width,
        device="cpu",
    )
    log.info(
        "Exporting to ONNX — input shape: [%d, %d, %d, %d] (NCHW)",
        args.batch_size, args.channels, args.height, args.width,
    )

    dynamic_axes = None
    if args.dynamic_axes:
        dynamic_axes = {
            "input":  {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch"},
        }

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=args.opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        verbose=args.verbose,
    )
    log.info("ONNX export complete: %s", onnx_path)

    if args.no_simplify:
        return onnx_path

    try:
        import onnx
        from onnxsim import simplify

        log.info("Simplifying ONNX graph with onnx-simplifier …")
        model_onnx = onnx.load(str(onnx_path))
        model_simplified, check = simplify(model_onnx)
        if not check:
            log.warning(
                "onnx-simplifier check failed — using the unsimplified model."
            )
            return onnx_path
        onnx.save(model_simplified, str(simplified_path))
        log.info("Simplified ONNX saved: %s", simplified_path)
        return simplified_path
    except ImportError:
        log.warning(
            "onnxsim not installed — skipping simplification.  "
            "Install with: pip install onnxsim"
        )
        return onnx_path

def onnx_to_tflite(onnx_path: pathlib.Path, args, workdir: pathlib.Path) -> pathlib.Path:
    """
    Convert ONNX → TFLite using onnx2tf.

    onnx2tf handles the critical NCHW (PyTorch) → NHWC (TFLite) transposition
    natively, avoiding the 'transpose extrapolation' performance penalty that
    occurs with the legacy onnx-tf tool.
    """
    try:
        import onnx2tf  # noqa: F401
    except ImportError:
        log.error(
            "onnx2tf is not installed.  Install with: pip install onnx2tf tensorflow"
        )
        sys.exit(1)

    savedmodel_dir = workdir / "saved_model"
    tflite_dir = workdir / "tflite_out"
    tflite_dir.mkdir(exist_ok=True)

    log.info("Converting ONNX → TF SavedModel + TFLite via onnx2tf …")
    log.info("  ONNX input layout : [N, C, H, W]  (NCHW)")
    log.info("  TFLite output layout : [N, H, W, C]  (NHWC)")

    import onnx2tf

    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(tflite_dir),
        non_verbose=not args.verbose,
    )

    # onnx2tf writes a .tflite file inside tflite_dir.
    tflite_files = list(tflite_dir.glob("*.tflite"))
    if not tflite_files:
        log.error(
            "onnx2tf did not produce a .tflite file in %s.  "
            "Check the conversion log above for errors.",
            tflite_dir,
        )
        sys.exit(1)

    raw_tflite = tflite_files[0]
    log.info("onnx2tf produced: %s", raw_tflite)

    if args.quantization == "none":
        return raw_tflite
    saved_model_paths = list(tflite_dir.glob("*/saved_model.pb"))
    if saved_model_paths:
        sm_dir = saved_model_paths[0].parent
    elif (tflite_dir / "saved_model.pb").exists():
        sm_dir = tflite_dir
    else:
        log.warning(
            "SavedModel not found in onnx2tf output.  "
            "Returning the raw FP32 TFLite and skipping quantisation."
        )
        return raw_tflite

    return apply_quantization(sm_dir, args, workdir)

def apply_quantization(savedmodel_dir: pathlib.Path, args, workdir: pathlib.Path) -> pathlib.Path:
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
        # Dynamic range quantisation — no calibration data required.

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
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    quantized_tflite.write_bytes(tflite_model)
    log.info("Quantised TFLite saved: %s (%.2f MB)", quantized_tflite,
             quantized_tflite.stat().st_size / 1e6)
    return quantized_tflite


def _make_representative_dataset(args):
    """
    Generator yielding calibration batches from a directory of images.
    Each sample is a float32 tensor with shape [1, H, W, C] (NHWC — TFLite layout).
    """
    from PIL import Image

    image_dir = pathlib.Path(args.representative_data)
    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )[: args.num_calibration_samples]

    if not image_paths:
        log.error(
            "No images found in --representative-data directory: %s", image_dir
        )
        sys.exit(1)

    log.info(
        "Using %d calibration images from: %s", len(image_paths), image_dir
    )

    def generator():
        for img_path in image_paths:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((args.width, args.height))
            arr = np.array(img, dtype=np.float32) / 255.0          # [H, W, C]
            arr = np.expand_dims(arr, axis=0)                        # [1, H, W, C]
            yield [arr]

    return generator

def validate_tflite(tflite_path: pathlib.Path, args):
    """Run a dummy inference on the TFLite model to confirm it loads correctly."""
    import tensorflow as tf

    log.info("Validating TFLite model …")
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    log.info("  Input  tensor: name=%s  shape=%s  dtype=%s",
             input_details[0]["name"],
             input_details[0]["shape"],
             input_details[0]["dtype"])
    log.info("  Output tensor: name=%s  shape=%s  dtype=%s",
             output_details[0]["name"],
             output_details[0]["shape"],
             output_details[0]["dtype"])

    # Feed a dummy input (NHWC layout — as expected by TFLite).
    dtype = input_details[0]["dtype"]
    shape = input_details[0]["shape"]         # e.g. [1, H, W, C]
    dummy = np.zeros(shape, dtype=dtype)
    interpreter.set_tensor(input_details[0]["index"], dummy)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])
    log.info("  Dummy inference ✓  Output shape: %s", output.shape)

def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        log.setLevel(logging.DEBUG)

    cleanup_workdir = False
    if args.workdir:
        workdir = pathlib.Path(args.workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = pathlib.Path(tempfile.mkdtemp(prefix="pth2tflite_"))
        cleanup_workdir = not args.keep_intermediate

    log.debug("Working directory: %s", workdir)

    output_path = pathlib.Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        model = load_pytorch_model(args)
        onnx_path = export_to_onnx(model, args, workdir)
        tflite_path = onnx_to_tflite(onnx_path, args, workdir)
        shutil.copy2(tflite_path, output_path)
        size_mb = output_path.stat().st_size / 1e6
        log.info("TFLite model written to: %s  (%.2f MB)", output_path, size_mb)

        if args.validate:
            validate_tflite(output_path, args)

        if args.keep_intermediate:
            log.info("Intermediate files kept at: %s", workdir)

    finally:
        if cleanup_workdir and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
            log.debug("Cleaned up working directory: %s", workdir)

    log.info("Done.")


if __name__ == "__main__":
    main()
