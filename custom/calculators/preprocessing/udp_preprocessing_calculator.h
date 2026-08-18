// Copyright 2026 DeKUT-DSAIL.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// UDPPreprocessingCalculator
// ──────────────────────────
// Processes all detected persons from one video frame at once:
//   1. Crop each bounding box from the full image.
//   2. Resize each crop to (target_width, target_height).
//   3. Normalise pixels to [0.0, 1.0] (float32).
//   4. Stack crops into a batched NHWC tensor [N, H, W, C].
//   5. Compute per-person centre (x_c, y_c) and scale (w/200, h/200).
//
// This mirrors the Python process_image() function and the tensor preparation
// block used during training / inference.
//
// Input streams:
//   IMAGE       – mediapipe::ImageFrame (full video frame, RGB or BGR).
//   DETECTIONS  – std::vector<mediapipe::Detection>
//                 Each detection must carry a RelativeBoundingBox
//                 (values in [0,1] relative to image dimensions).
//
// Output streams:
//   TENSORS  – std::vector<mediapipe::Tensor>
//              One tensor of shape [N, target_height, target_width, 3].
//   CENTERS  – std::vector<float>, flattened [N × 2]: (x_c, y_c) in pixels.
//   SCALES   – std::vector<float>, flattened [N × 2]: (w/200, h/200).
//
// Input side packets:
//   TARGET_WIDTH  (int) — resize width,  e.g. 192.
//   TARGET_HEIGHT (int) — resize height, e.g. 256.
//
// Example graph node:
//   node {
//     calculator: "UDPPreprocessingCalculator"
//     input_stream:      "IMAGE:video_frame"
//     input_stream:      "DETECTIONS:person_detections"
//     input_side_packet: "TARGET_WIDTH:model_input_width"
//     input_side_packet: "TARGET_HEIGHT:model_input_height"
//     output_stream: "TENSORS:preprocessed_tensors"
//     output_stream: "CENTERS:person_centers"
//     output_stream: "SCALES:person_scales"
//   }

#ifndef CUSTOM_CALCULATORS_PREPROCESSING_UDP_PREPROCESSING_CALCULATOR_H_
#define CUSTOM_CALCULATORS_PREPROCESSING_UDP_PREPROCESSING_CALCULATOR_H_

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

class UDPPreprocessingCalculator : public mediapipe::CalculatorBase {
 public:
  UDPPreprocessingCalculator() = default;
  ~UDPPreprocessingCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);

  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;
  absl::Status Close(mediapipe::CalculatorContext* cc) override;

 private:
  int target_width_  = 192;  // default model input width
  int target_height_ = 256;  // default model input height
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_PREPROCESSING_UDP_PREPROCESSING_CALCULATOR_H_
