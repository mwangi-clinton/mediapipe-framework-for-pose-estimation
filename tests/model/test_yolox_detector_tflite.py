#!/usr/bin/env python3
"""
Unit tests for the converted GolfPose YOLOX-S detector TFLite model
and letterbox unpadding geometry.
"""

import os
import pathlib
import unittest
import numpy as np


class TestGolfPoseYOLOXDetectorTFLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cls.model_path = repo_root / "models" / "weights" / "golfpose_detector_1cls_yolox_s.tflite"

    def test_model_file_exists(self):
        self.assertTrue(self.model_path.exists(), f"Model file not found at {self.model_path}")
        size_mb = self.model_path.stat().st_size / 1e6
        self.assertGreater(size_mb, 30.0, f"Model file size ({size_mb:.2f} MB) is unexpectedly small")

    def test_interpreter_loading_and_tensor_signatures(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Check input
        self.assertEqual(len(input_details), 1)
        inp = input_details[0]
        np.testing.assert_array_equal(inp["shape"], [1, 640, 640, 3])
        self.assertEqual(inp["dtype"], np.float32)

        # Check outputs (boxes [1, 8400, 4] and scores [1, 8400, 1])
        self.assertEqual(len(output_details), 2)
        shapes = [list(out["shape"]) for out in output_details]
        self.assertIn([1, 8400, 4], shapes)
        self.assertIn([1, 8400, 1], shapes)

        for out in output_details:
            self.assertEqual(out["dtype"], np.float32)

    def test_dummy_inference_execution(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Generate dummy 640x640 frame with YOLOX background color (114)
        dummy_input = np.full((1, 640, 640, 3), 114.0, dtype=np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        for out in output_details:
            result = interpreter.get_tensor(out["index"])
            # Ensure no NaNs or Infs
            self.assertFalse(np.isnan(result).any(), f"Output {out['name']} contains NaN values")
            self.assertFalse(np.isinf(result).any(), f"Output {out['name']} contains Inf values")

            # Check scores tensor range [0, 1]
            if list(out["shape"]) == [1, 8400, 1]:
                self.assertTrue((result >= 0.0).all(), "Scores contain negative values")
                self.assertTrue((result <= 1.0).all(), "Scores contain values > 1.0")

    def test_letterbox_and_unpadding_geometry(self):
        """Test letterbox coordinate mapping and unpadding across aspect ratios."""
        test_resolutions = [
            (1920, 1080),  # 16:9 Landscape
            (1280, 720),   # 16:9 Landscape
            (640, 480),    # 4:3 Landscape
            (720, 1280),   # 9:16 Portrait
            (1000, 1000),  # 1:1 Square
        ]

        target_size = 640.0

        for orig_w, orig_h in test_resolutions:
            scale = min(target_size / orig_w, target_size / orig_h)
            scaled_w = round(orig_w * scale)
            scaled_h = round(orig_h * scale)
            pad_x = (target_size - scaled_w) / 2.0
            pad_y = (target_size - scaled_h) / 2.0

            # Test a known normalized point (x=0.35, y=0.45) in the original image
            orig_norm_x = 0.35
            orig_norm_y = 0.45
            pixel_x = orig_norm_x * orig_w
            pixel_y = orig_norm_y * orig_h

            # Map into letterbox network space [0, 640]
            net_x = pixel_x * scale + pad_x
            net_y = pixel_y * scale + pad_y

            # Unpad back to original pixel coordinates
            unpad_x = (net_x - pad_x) / scale
            unpad_y = (net_y - pad_y) / scale

            # Normalize to original image dimensions
            unpad_norm_x = unpad_x / orig_w
            unpad_norm_y = unpad_y / orig_h

            self.assertAlmostEqual(orig_norm_x, unpad_norm_x, places=5)
            self.assertAlmostEqual(orig_norm_y, unpad_norm_y, places=5)


class TestGolfPoseYOLOX2clsDetectorTFLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cls.model_path = repo_root / "models" / "weights" / "golfpose_detector_2cls_yolox_s.tflite"

    def test_model_file_exists(self):
        self.assertTrue(self.model_path.exists(), f"Model file not found at {self.model_path}")
        size_mb = self.model_path.stat().st_size / 1e6
        self.assertGreater(size_mb, 30.0, f"Model file size ({size_mb:.2f} MB) is unexpectedly small")

    def test_interpreter_loading_and_tensor_signatures(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Check input
        self.assertEqual(len(input_details), 1)
        inp = input_details[0]
        np.testing.assert_array_equal(inp["shape"], [1, 640, 640, 3])
        self.assertEqual(inp["dtype"], np.float32)

        # Check outputs (boxes [1, 8400, 4] and scores [1, 8400, 2])
        self.assertEqual(len(output_details), 2)
        shapes = [list(out["shape"]) for out in output_details]
        self.assertIn([1, 8400, 4], shapes)
        self.assertIn([1, 8400, 2], shapes)

        for out in output_details:
            self.assertEqual(out["dtype"], np.float32)

    def test_dummy_inference_execution(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        dummy_input = np.full((1, 640, 640, 3), 114.0, dtype=np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        for out in output_details:
            result = interpreter.get_tensor(out["index"])
            self.assertFalse(np.isnan(result).any(), f"Output {out['name']} contains NaN values")
            self.assertFalse(np.isinf(result).any(), f"Output {out['name']} contains Inf values")

            # Check scores tensor range [0, 1]
            if list(out["shape"]) == [1, 8400, 2]:
                self.assertTrue((result >= 0.0).all(), "Scores contain negative values")
                self.assertTrue((result <= 1.0).all(), "Scores contain values > 1.0")


if __name__ == "__main__":
    unittest.main()

