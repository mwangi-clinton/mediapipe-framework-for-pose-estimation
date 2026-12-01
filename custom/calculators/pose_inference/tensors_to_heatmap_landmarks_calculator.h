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

#ifndef CUSTOM_CALCULATORS_POSE_INFERENCE_TENSORS_TO_HEATMAP_LANDMARKS_CALCULATOR_H_
#define CUSTOM_CALCULATORS_POSE_INFERENCE_TENSORS_TO_HEATMAP_LANDMARKS_CALCULATOR_H_

#include "absl/status/status.h"
#include "mediapipe/framework/calculator_framework.h"

namespace dsail {

// Decodes a 4D NHWC pose heatmap tensor [1, H, W, K] (e.g. [1, 64, 48, 17]
// from MMPose HeatmapHead / UDPHeatmap) into a mediapipe::NormalizedLandmarkList
// with coordinates normalized to [0, 1] in the model input crop.
//
// Inputs:
//   TENSORS - std::vector<mediapipe::Tensor> (first tensor [1, H, W, K] float32)
// Outputs:
//   NORM_LANDMARKS - mediapipe::NormalizedLandmarkList
class TensorsToHeatmapLandmarksCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc);
  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;
  absl::Status Close(mediapipe::CalculatorContext* cc) override;

 private:
  int num_keypoints_ = 17;
  bool use_udp_ = true;
  bool subpixel_refinement_ = true;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSE_INFERENCE_TENSORS_TO_HEATMAP_LANDMARKS_CALCULATOR_H_
