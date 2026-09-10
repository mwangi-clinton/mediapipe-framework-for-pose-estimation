#!/usr/bin/env python3
"""
Unit tests for the UDP top-down human pose estimation model (EfficientNet TFLite)
and UDP coordinate transformation geometry.
"""

import os
import pathlib
import unittest
import numpy as np


class TestPoseModelTFLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cls.model_path = repo_root / "models" / "weights" / "efficientnet_b0.tflite"

    def test_model_file_exists(self):
        self.assertTrue(self.model_path.exists(), f"Model file not found at {self.model_path}")
        size_mb = self.model_path.stat().st_size / 1e6
        self.assertGreater(size_mb, 20.0, f"Model file size ({size_mb:.2f} MB) is unexpectedly small")

    def test_interpreter_loading_and_tensor_signatures(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Input tensor: [1, 256, 192, 3] float32 (H=256, W=192, C=3)
        self.assertEqual(len(input_details), 1)
        inp = input_details[0]
        np.testing.assert_array_equal(inp["shape"], [1, 256, 192, 3])
        self.assertEqual(inp["dtype"], np.float32)

        # Output tensor: [1, 64, 48, 17] float32 (H_hm=64, W_hm=48, K=17 keypoints)
        self.assertEqual(len(output_details), 1)
        out = output_details[0]
        np.testing.assert_array_equal(out["shape"], [1, 64, 48, 17])
        self.assertEqual(out["dtype"], np.float32)

    def test_dummy_inference_execution(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Dummy normalized image input [0, 1]
        dummy_input = np.random.uniform(0.0, 1.0, size=(1, 256, 192, 3)).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        heatmaps = interpreter.get_tensor(output_details[0]["index"])
        self.assertFalse(np.isnan(heatmaps).any(), "Heatmaps contain NaN values")
        self.assertFalse(np.isinf(heatmaps).any(), "Heatmaps contain Inf values")
        self.assertEqual(heatmaps.shape, (1, 64, 48, 17))

    def test_udp_preprocessing_and_decoding_coordinate_mapping(self):
        """
        Verify the mathematical consistency of UDP coordinate transformation
        between UDP preprocessing (crop & scale) and postprocessing keypoint decoding.
        """
        img_w, img_h = 640, 480
        # Given a normalized bounding box for a person
        x_center_norm, y_center_norm = 0.45, 0.50
        w_norm, h_norm = 0.50, 0.80

        # Pixel space bounding box
        cx = x_center_norm * img_w  # 288.0
        cy = y_center_norm * img_h  # 240.0
        bw = w_norm * img_w         # 320.0
        bh = h_norm * img_h         # 384.0

        # UDP scale convention used in MMPose / UDPPreprocessingCalculator:
        # scale = bbox_dim / 200.0
        scale_x = bw / 200.0
        scale_y = bh / 200.0
        self.assertAlmostEqual(scale_x, 1.6)
        self.assertAlmostEqual(scale_y, 1.92)

        # Target heatmap dimensions: 64 height, 48 width
        hm_h, hm_w = 64, 48

        # Test center of heatmap (hm_x = (hm_w - 1)/2 = 23.5, hm_y = (hm_h - 1)/2 = 31.5)
        # Should map exactly back to the center of the bounding box (cx, cy)
        hm_cx = (hm_w - 1) / 2.0
        hm_cy = (hm_h - 1) / 2.0

        # UDP post-processing transform:
        # scale_factor = 200.0 / (hm_dim - 1.0)
        # orig_x = (hm_x - (hm_w - 1)/2) * scale_x * (200.0 / (hm_w - 1)) + cx
        step_x = (scale_x * 200.0) / (hm_w - 1.0)
        step_y = (scale_y * 200.0) / (hm_h - 1.0)

        mapped_cx = (hm_cx - (hm_w - 1.0) / 2.0) * step_x + cx
        mapped_cy = (hm_cy - (hm_h - 1.0) / 2.0) * step_y + cy

        self.assertAlmostEqual(mapped_cx, cx, places=4)
        self.assertAlmostEqual(mapped_cy, cy, places=4)

        # Test top-left of crop (hm_x = 0, hm_y = 0)
        mapped_x0 = (0.0 - (hm_w - 1.0) / 2.0) * step_x + cx
        mapped_y0 = (0.0 - (hm_h - 1.0) / 2.0) * step_y + cy
        expected_x0 = cx - bw / 2.0
        expected_y0 = cy - bh / 2.0

        self.assertAlmostEqual(mapped_x0, expected_x0, places=4)
        self.assertAlmostEqual(mapped_y0, expected_y0, places=4)


if __name__ == "__main__":
    unittest.main()
