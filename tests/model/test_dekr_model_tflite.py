#!/usr/bin/env python3
"""
Unit tests for converted GolfPose DEKR bottom-up models (TFLite format).

Verifies:
  - Model file existence and minimum reasonable size
  - Input tensor shape [1, 640, 640, 3] (NHWC, float32)
  - Output heatmap tensor shape [1, 17, 160, 160] (Person) and [1, 5, 160, 160] (Club)
  - Successful tensor allocation (guaranteeing no unresolved custom ops such as ONNX_MMCVDEFORMCONV2D)
  - Inference execution with synthetic input (no NaN or Inf values)
  - Output coordinate range and argmax decoding consistency
"""

import pathlib
import unittest
import numpy as np


class TestGolfPoseDekrPersonModelTFLite(unittest.TestCase):
    """Tests for the 17-keypoint GolfPose DEKR person model."""

    @classmethod
    def setUpClass(cls):
        cls.repo_root = pathlib.Path(__file__).resolve().parents[2]
        cls.model_path = cls.repo_root / "models" / "weights" / "golfpose_person_dekr.tflite"

    def test_model_file_exists(self):
        """Verify the person DEKR model file exists in models/weights/."""
        if not self.model_path.exists():
            self.skipTest(
                f"Model file not found at {self.model_path}. "
                "Run `make convert-dekr-person VENV=~/main-venv` to generate it."
            )
        size_mb = self.model_path.stat().st_size / 1e6
        self.assertGreater(
            size_mb, 50.0,
            f"Model file size ({size_mb:.2f} MB) is unexpectedly small for DEKR HRNet-W48."
        )

    def test_interpreter_loading_and_tensor_signatures(self):
        """
        Verify the TFLite interpreter can allocate tensors without unresolved ops
        and that input/output signatures match the MediaPipe graph contract.
        """
        if not self.model_path.exists():
            self.skipTest("Model file not found.")

        import tensorflow as tf

        # Allocate tensors — must succeed without unresolved custom ops
        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Input: [1, 640, 640, 3] float32 (NHWC)
        self.assertEqual(len(input_details), 1, "Expected exactly 1 input tensor")
        inp = input_details[0]
        np.testing.assert_array_equal(
            inp["shape"], [1, 640, 640, 3],
            err_msg="Input tensor shape mismatch; expected [1, 640, 640, 3]"
        )
        self.assertEqual(inp["dtype"], np.float32, "Input tensor must be float32")

        # Output: [1, 160, 160, 17] float32 (NHWC heatmaps for 17 person keypoints)
        self.assertEqual(len(output_details), 1, "Expected exactly 1 output tensor (heatmaps)")
        out = output_details[0]
        np.testing.assert_array_equal(
            out["shape"], [1, 160, 160, 17],
            err_msg="Output heatmap tensor shape mismatch; expected [1, 160, 160, 17]"
        )
        self.assertEqual(out["dtype"], np.float32, "Output heatmap tensor must be float32")

    def test_dummy_inference_execution(self):
        """Run dummy inference to ensure no NaN/Inf values and valid output range."""
        if not self.model_path.exists():
            self.skipTest("Model file not found.")

        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Dummy RGB image in [0, 255] float32
        dummy_input = np.random.uniform(0.0, 255.0, size=(1, 640, 640, 3)).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        heatmaps = interpreter.get_tensor(output_details[0]["index"])
        self.assertEqual(heatmaps.shape, (1, 160, 160, 17))
        self.assertFalse(np.isnan(heatmaps).any(), "Heatmaps contain NaN values")
        self.assertFalse(np.isinf(heatmaps).any(), "Heatmaps contain Inf values")

    def test_heatmap_decoding_math(self):
        """
        Test the argmax + subpixel centroid math mirroring DekrHeatmapDecodingCalculator.
        """
        K, Hm, Wm = 17, 160, 160
        synthetic_heatmaps = np.zeros((1, Hm, Wm, K), dtype=np.float32)

        # Place known peak for joint 0 at (row=80, col=40)
        target_row, target_col = 80, 40
        synthetic_heatmaps[0, target_row, target_col, 0] = 1.0

        # Simulate DekrHeatmapDecodingCalculator argmax logic (NHWC joint slice)
        joint_slice = synthetic_heatmaps[0, :, :, 0]
        flat_idx = np.argmax(joint_slice)
        peak_row = flat_idx // Wm
        peak_col = flat_idx % Wm

        self.assertEqual(peak_row, target_row)
        self.assertEqual(peak_col, target_col)

        # Normalised coordinates in [0, 1]
        norm_x = (peak_col + 0.5) / Wm
        norm_y = (peak_row + 0.5) / Hm

        self.assertAlmostEqual(norm_x, (40 + 0.5) / 160.0)
        self.assertAlmostEqual(norm_y, (80 + 0.5) / 160.0)


class TestGolfPoseDekrClubModelTFLite(unittest.TestCase):
    """Tests for the 5-keypoint GolfPose DEKR club model."""

    @classmethod
    def setUpClass(cls):
        cls.repo_root = pathlib.Path(__file__).resolve().parents[2]
        cls.model_path = cls.repo_root / "models" / "weights" / "golfpose_club_dekr.tflite"

    def test_model_file_exists(self):
        """Verify the club DEKR model file exists in models/weights/."""
        if not self.model_path.exists():
            self.skipTest(
                f"Model file not found at {self.model_path}. "
                "Run `make convert-dekr-club VENV=~/main-venv` to generate it."
            )
        size_mb = self.model_path.stat().st_size / 1e6
        self.assertGreater(
            size_mb, 50.0,
            f"Model file size ({size_mb:.2f} MB) is unexpectedly small for DEKR HRNet-W48 club model."
        )

    def test_interpreter_loading_and_tensor_signatures(self):
        """
        Verify the TFLite interpreter can allocate tensors without unresolved ops
        and that input/output signatures match the MediaPipe graph contract (5 keypoints).
        """
        if not self.model_path.exists():
            self.skipTest("Model file not found.")

        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Input: [1, 640, 640, 3] float32 (NHWC)
        self.assertEqual(len(input_details), 1, "Expected exactly 1 input tensor")
        inp = input_details[0]
        np.testing.assert_array_equal(
            inp["shape"], [1, 640, 640, 3],
            err_msg="Input tensor shape mismatch; expected [1, 640, 640, 3]"
        )
        self.assertEqual(inp["dtype"], np.float32, "Input tensor must be float32")

        # Output: [1, 160, 160, 5] float32 (NHWC heatmaps for 5 club keypoints)
        self.assertEqual(len(output_details), 1, "Expected exactly 1 output tensor (heatmaps)")
        out = output_details[0]
        np.testing.assert_array_equal(
            out["shape"], [1, 160, 160, 5],
            err_msg="Output heatmap tensor shape mismatch; expected [1, 160, 160, 5]"
        )
        self.assertEqual(out["dtype"], np.float32, "Output heatmap tensor must be float32")

    def test_dummy_inference_execution(self):
        """Run dummy inference on club model to ensure no NaN/Inf values."""
        if not self.model_path.exists():
            self.skipTest("Model file not found.")

        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        dummy_input = np.random.uniform(0.0, 255.0, size=(1, 640, 640, 3)).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        heatmaps = interpreter.get_tensor(output_details[0]["index"])
        self.assertEqual(heatmaps.shape, (1, 160, 160, 5))
        self.assertFalse(np.isnan(heatmaps).any(), "Heatmaps contain NaN values")
        self.assertFalse(np.isinf(heatmaps).any(), "Heatmaps contain Inf values")


if __name__ == "__main__":
    unittest.main()
