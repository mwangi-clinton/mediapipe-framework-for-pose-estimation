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
// KeypointDecodingCalculator
// ──────────────────────────
// Takes the TFLite heatmap output tensor and the centres/scales produced by
// UDPPreprocessingCalculator, and decodes them into image-space keypoints.
//
// Input streams:
//   TENSORS      – std::vector<mediapipe::Tensor> — heatmaps from TFLite.
//                  Expected shape after TFLite inference: [N, 64, 48, 17]
//                  (NHWC, i.e. N persons × H_hm × W_hm × K keypoints).
//                  The calculator transposes internally to [N, K, H, W].
//   CENTERS      – std::vector<float>, flattened [N × 2] (x_c, y_c).
//   SCALES       – std::vector<float>, flattened [N × 2] (w/200, h/200).
//
// Output stream:
//   POSE_LANDMARKS – std::vector<mediapipe::LandmarkList>
//                    One LandmarkList per detected person.
//                    Each LandmarkList has K=17 landmarks in COCO order.
//
// Calculator options (KeypointDecodingCalculatorOptions proto):
//   use_udp          (bool,   default true)
//   post_process     (string, default "default")
//   kernel           (int,    default 11)
//   target_type      (string, default "GaussianHeatmap")
//   confidence_threshold (float, default 0.0)
//
// Example graph node:
//   node {
//     calculator: "KeypointDecodingCalculator"
//     input_stream: "TENSORS:heatmap_tensors"
//     input_stream: "CENTERS:person_centers"
//     input_stream: "SCALES:person_scales"
//     output_stream: "POSE_LANDMARKS:pose_landmarks"
//     options: {
//       [dsail.KeypointDecodingCalculatorOptions.ext] {
//         use_udp: true
//         post_process: "default"
//         kernel: 11
//       }
//     }
//   }

#ifndef CUSTOM_CALCULATORS_POSTPROCESSING_KEYPOINT_DECODING_CALCULATOR_H_
#define CUSTOM_CALCULATORS_POSTPROCESSING_KEYPOINT_DECODING_CALCULATOR_H_

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

class KeypointDecodingCalculator : public mediapipe::CalculatorBase {
 public:
  KeypointDecodingCalculator() = default;
  ~KeypointDecodingCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);

  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;
  absl::Status Close(mediapipe::CalculatorContext* cc) override;

 private:
  bool use_udp_ = true;
  std::string post_process_ = "default";
  int kernel_ = 11;
  std::string target_type_ = "GaussianHeatmap";
  float confidence_threshold_ = 0.0f;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSTPROCESSING_KEYPOINT_DECODING_CALCULATOR_H_
