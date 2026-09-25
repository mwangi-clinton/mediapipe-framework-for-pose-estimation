#!/usr/bin/env python3
"""
Unit tests for the GolfPose RTMPose top-down human pose estimation model (TFLite).
Verifies tensor signatures, output distributions, and successful loading.
"""

import os
import pathlib
import unittest
import numpy as np


class TestRTMPoseModelTFLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cls.model_path = repo_root / "models" / "weights" / "golfpose_rtmpose_t_256x192.tflite"

    def test_model_file_exists(self):
        self.assertTrue(self.model_path.exists(), f"Model file not found at {self.model_path}. You may need to run 'make convert-rtmpose' first.")
        size_mb = self.model_path.stat().st_size / 1e6
        self.assertGreater(size_mb, 1.0, f"Model file size ({size_mb:.2f} MB) is unexpectedly small")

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

        # Output tensors: simcc_x, simcc_y
        self.assertEqual(len(output_details), 2)
        
        # Sort by name just in case
        output_details = sorted(output_details, key=lambda x: x["name"])
        
        out_0 = output_details[0]
        out_1 = output_details[1]
        
        # Expected outputs: 
        # simcc_x: [1, 22, 192 * split_ratio] -> likely [1, 22, 384] if split_ratio=2
        # simcc_y: [1, 22, 256 * split_ratio] -> likely [1, 22, 512] if split_ratio=2
        # We'll just verify the dimensions and the 1st/2nd dimension
        
        self.assertEqual(len(out_0["shape"]), 3)
        self.assertEqual(len(out_1["shape"]), 3)
        
        self.assertEqual(out_0["shape"][0], 1)
        self.assertEqual(out_1["shape"][0], 1)
        
        # Keypoints
        self.assertEqual(out_0["shape"][1], 22)
        self.assertEqual(out_1["shape"][1], 22)
        
        self.assertEqual(out_0["dtype"], np.float32)
        self.assertEqual(out_1["dtype"], np.float32)

    def test_dummy_inference_execution(self):
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Dummy input: raw RGB [0, 255]
        dummy_input = np.random.uniform(0.0, 255.0, size=(1, 256, 192, 3)).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()

        out_0 = interpreter.get_tensor(output_details[0]["index"])
        out_1 = interpreter.get_tensor(output_details[1]["index"])
        
        self.assertFalse(np.isnan(out_0).any(), "simcc output contains NaN values")
        self.assertFalse(np.isinf(out_0).any(), "simcc output contains Inf values")
        
        self.assertFalse(np.isnan(out_1).any(), "simcc output contains NaN values")
        self.assertFalse(np.isinf(out_1).any(), "simcc output contains Inf values")


if __name__ == "__main__":
    unittest.main()
