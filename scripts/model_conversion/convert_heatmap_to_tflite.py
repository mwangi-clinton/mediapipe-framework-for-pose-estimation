#!/usr/bin/env python3
"""
convert_heatmap_to_tflite.py
============================
Converts an MMPose top-down Heatmap model (such as CAKD CustomLargeCNN +
CoordAttention + HeatmapHead) from PyTorch (.pth) to TFLite (.tflite).

Input contract of the exported TFLite model:
  - Shape:  [1, height, width, 3] (NHWC, default 256x192)
  - Range:  RGB float32 in [0.0, 1.0]
  - ImageNet mean/std normalization ([0.485, 0.456, 0.406] / [0.229, 0.224, 0.225])
    is baked directly into the exported graph so MediaPipe's ImageToTensorCalculator
    only needs output_tensor_float_range { min: 0.0 max: 1.0 }.

Output contract of the exported TFLite model:
  - Single tensor `heatmaps` of shape [1, 64, 48, 17] (NHWC) for 256x192 input.
"""

import argparse
import logging
import os
import pathlib
import shutil
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("convert_heatmap")


class MMPoseHeatmapWrapper(nn.Module):
    """Wraps a TopdownPoseEstimator (HeatmapHead) for clean ONNX/TFLite export."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        # Matches PoseDataPreprocessor:
        #   mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], bgr_to_rgb=True
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.model(x, data_samples=None, mode="tensor")


def extract_student_state_dict(ckpt: dict) -> dict:
    """Extracts clean student weights whether stored directly or under `student.`."""
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    if any(k.startswith("student.") for k in sd):
        sd = {k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")}
    return sd


def export_to_onnx(model: nn.Module, args, workdir: pathlib.Path) -> pathlib.Path:
    onnx_path = workdir / "model.onnx"
    simplified_path = workdir / "model_simplified.onnx"

    dummy_input = torch.randn(1, 3, args.height, args.width, device="cpu")
    log.info("Exporting to ONNX — input shape: [1, 3, %d, %d] (NCHW)", args.height, args.width)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=args.opset,
        input_names=["input"],
        output_names=["heatmaps"],
        do_constant_folding=True,
    )
    log.info("ONNX export complete: %s", onnx_path)

    if not args.no_simplify:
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
            log.warning("onnx-simplifier check failed — using unsimplified ONNX.")
        except ImportError:
            log.warning("onnxsim not installed — skipping simplification.")

    return onnx_path


def quantize_model_ir_fp16_weights(model_ir):
    """Apply standard XNNPACK-compatible FP16 weight quantization to a ModelIR.

    Stores constant float32 filter weights of CONV_2D / DEPTHWISE_CONV_2D /
    TRANSPOSE_CONV / FULLY_CONNECTED ops in FLOAT16 and places all DEQUANTIZE
    (v2) ops together at the front of the operator list (matching TFLiteConverter)
    so XNNPACK fuses the entire compute graph into a single DELEGATE subgraph
    instead of fragmenting into dozens of tiny partitions.
    """
    from onnx2tf.tflite_builder.ir import OperatorIR, TensorIR

    weight_ops = {"CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV", "FULLY_CONNECTED"}
    graph_inputs = set(model_ir.inputs)
    dequantized_map = {}
    dequant_ops = []
    num_quantized = 0

    for op in model_ir.operators:
        if op.op_type in weight_ops and len(op.inputs) >= 2:
            w_name = op.inputs[1]
            if w_name in dequantized_map:
                op.inputs[1] = dequantized_map[w_name]
            else:
                tensor = model_ir.tensors.get(w_name)
                if (
                    tensor is not None
                    and w_name not in graph_inputs
                    and tensor.data is not None
                    and tensor.dtype == "FLOAT32"
                ):
                    arr = np.asarray(tensor.data, dtype=np.float32)
                    if arr.size >= 16:
                        tensor.data = arr.astype(np.float16)
                        tensor.dtype = "FLOAT16"

                        deq_name = f"{w_name}_fp16_dequant"
                        idx = 1
                        while deq_name in model_ir.tensors:
                            deq_name = f"{w_name}_fp16_dequant_{idx}"
                            idx += 1

                        model_ir.tensors[deq_name] = TensorIR(
                            name=deq_name,
                            dtype="FLOAT32",
                            shape=list(tensor.shape),
                            shape_signature=(
                                list(tensor.shape_signature)
                                if tensor.shape_signature is not None
                                else list(tensor.shape)
                            ),
                            data=None,
                            is_variable=False,
                            quantization=None,
                        )
                        dequant_ops.append(
                            OperatorIR(
                                op_type="DEQUANTIZE",
                                inputs=[w_name],
                                outputs=[deq_name],
                                options={},
                                version=2,
                            )
                        )
                        dequantized_map[w_name] = deq_name
                        op.inputs[1] = deq_name
                        num_quantized += 1

    # Hoist all static weight DEQUANTIZE ops to the beginning of the graph so
    # all compute ops stay contiguous for single-partition XNNPACK delegation.
    model_ir.operators = dequant_ops + list(model_ir.operators)
    log.info(
        "FP16 weight quantization applied to %d weight tensors (hoisted to front for single XNNPACK delegate).",
        num_quantized,
    )
    return model_ir


def onnx_to_tflite(onnx_path: pathlib.Path, args, workdir: pathlib.Path) -> pathlib.Path:
    try:
        import onnx
        from onnx2tf.tflite_builder.lower_from_onnx2tf import lower_onnx_to_ir
        from onnx2tf.tflite_builder.model_writer import write_model_file
        from onnx2tf.tflite_builder.quantization import (
            build_dynamic_range_quantized_model_ir,
        )
        from onnx2tf.tflite_builder.schema_loader import load_schema_module
    except ImportError as exc:
        log.error("Missing onnx/onnx2tf dependency (%s). Install with: pip install onnx onnx2tf", exc)
        sys.exit(1)

    tflite_dir = workdir / "tflite_out"
    tflite_dir.mkdir(exist_ok=True)

    log.info("Lowering ONNX -> NHWC ModelIR via onnx2tf.tflite_builder...")
    onnx_model = onnx.load(str(onnx_path))
    model_ir = lower_onnx_to_ir(
        onnx_graph=onnx_model,
        output_file_name="model",
        transpose_inputs_to_nhwc=True,
    )

    if args.quantization == "fp16":
        model_ir = quantize_model_ir_fp16_weights(model_ir)
    elif args.quantization == "int8_dynamic":
        log.info("Applying INT8 dynamic-range weight quantization on ModelIR...")
        model_ir = build_dynamic_range_quantized_model_ir(model_ir)

    out_tflite = workdir / f"model_{args.quantization}.tflite"
    schema_tflite = load_schema_module(str(tflite_dir))
    log.info("Serializing TFLite flatbuffer (%s)...", args.quantization)
    write_model_file(
        schema_tflite=schema_tflite,
        model_ir=model_ir,
        output_tflite_path=str(out_tflite),
    )
    return out_tflite


def validate_tflite(tflite_path: pathlib.Path, pt_model: nn.Module, height: int, width: int):
    import tensorflow as tf

    log.info("Validating TFLite model against PyTorch output...")
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    in_detail = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()
    log.info("  Input : name=%s shape=%s dtype=%s", in_detail["name"], in_detail["shape"], in_detail["dtype"])
    for idx, od in enumerate(out_details):
        log.info("  Output %d: name=%s shape=%s dtype=%s", idx, od["name"], od["shape"], od["dtype"])

    np_img_nhwc = np.random.rand(1, height, width, 3).astype(np.float32)
    interpreter.set_tensor(in_detail["index"], np_img_nhwc)
    interpreter.invoke()
    tf_out_nhwc = interpreter.get_tensor(out_details[0]["index"])  # [1, 64, 48, 17]

    with torch.no_grad():
        pt_in_nchw = torch.from_numpy(np.transpose(np_img_nhwc, (0, 3, 1, 2)))
        pt_out_nchw = pt_model(pt_in_nchw).numpy()  # [1, 17, 64, 48]
    pt_out_nhwc = np.transpose(pt_out_nchw, (0, 2, 3, 1))

    max_diff = float(np.max(np.abs(tf_out_nhwc - pt_out_nhwc)))
    mean_diff = float(np.mean(np.abs(tf_out_nhwc - pt_out_nhwc)))
    log.info("  PyTorch vs TFLite diff — max_abs=%.6f  mean_abs=%.6f", max_diff, mean_diff)


def main():
    parser = argparse.ArgumentParser(
        description="Convert an MMPose top-down Heatmap model (.pth) to TFLite (.tflite)."
    )
    parser.add_argument("-c", "--config", required=True, help="Path to MMPose config (.py)")
    parser.add_argument("-i", "--checkpoint", required=True, help="Path to PyTorch checkpoint (.pth)")
    parser.add_argument("-o", "--output", required=True, help="Destination .tflite path")
    parser.add_argument("-H", "--height", type=int, default=256, help="Input height (default: 256)")
    parser.add_argument("-W", "--width", type=int, default=192, help="Input width (default: 192)")
    parser.add_argument(
        "-q",
        "--quantization",
        choices=["none", "fp16", "int8_dynamic"],
        default="fp16",
        help="Quantization mode (default: fp16)",
    )
    parser.add_argument(
        "--cakd-dir",
        default=os.path.expandvars("$HOME/projects/dsail-projects/cross-architecture-knowledge-distillation"),
        help="Path to cross-architecture-knowledge-distillation repository",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--no-simplify", action="store_true", help="Skip onnx-simplifier")
    parser.add_argument("--validate", action="store_true", help="Validate TFLite output against PyTorch")
    args = parser.parse_args()

    cakd_root = os.path.abspath(os.path.expanduser(args.cakd_dir))
    if cakd_root not in sys.path:
        sys.path.insert(0, cakd_root)

    config_path = os.path.abspath(os.path.expanduser(args.config))
    ckpt_path = os.path.abspath(os.path.expanduser(args.checkpoint))

    import mmpose  # noqa: F401
    from mmpose.apis import init_model

    log.info("Building MMPose model from config: %s", config_path)
    orig_dir = os.getcwd()
    try:
        os.chdir(cakd_root)
        model = init_model(config_path, checkpoint=None, device="cpu")
    finally:
        os.chdir(orig_dir)

    log.info("Loading checkpoint weights: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = extract_student_state_dict(ckpt)
    model.load_state_dict(state_dict, strict=True)
    log.info("Checkpoint loaded with strict=True (%d tensors).", len(state_dict))

    wrapper = MMPoseHeatmapWrapper(model).eval()

    workdir = pathlib.Path(tempfile.mkdtemp(prefix="heatmap_tflite_"))
    try:
        onnx_path = export_to_onnx(wrapper, args, workdir)
        tflite_path = onnx_to_tflite(onnx_path, args, workdir)

        out_path = pathlib.Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tflite_path, out_path)

        size_mb = out_path.stat().st_size / 1e6
        log.info("Saved TFLite model: %s (%.2f MB)", out_path, size_mb)

        if args.validate:
            validate_tflite(out_path, wrapper, args.height, args.width)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
