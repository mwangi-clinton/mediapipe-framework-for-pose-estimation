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
// TensorsToSimCCLandmarksCalculator
// ─────────────────────────────────
// Decodes the SimCC (RTMCC / RTMPose-style) output of a top-down keypoint
// model into normalized landmarks.
//
// The model produces two coordinate-classification tensors:
//   pred_x : [1, K, input_width  * simcc_split_ratio]   (e.g. [1, 17, 384])
//   pred_y : [1, K, input_height * simcc_split_ratio]   (e.g. [1, 17, 512])
//
// For each keypoint k:
//   x_px = argmax(pred_x[k]) / simcc_split_ratio
//   y_px = argmax(pred_y[k]) / simcc_split_ratio
// and the normalized outputs are x_px / input_width, y_px / input_height,
// i.e. coordinates in [0, 1] of the model-input crop. The per-keypoint
// visibility score is
//   min(conf_x, conf_y),  conf_axis = sum(softmax[argmax-k .. argmax+k])
// the softmax probability mass in a small window (k = confidence_window_radius
// bins, default 5) around the argmax of each axis. This yields a stable 0..1
// confidence, so thresholds around 0.3-0.5 are meaningful downstream.
//
// Input stream:
//   TENSORS – std::vector<mediapipe::Tensor>, exactly the two output tensors
//             of the SimCC model. The calculator identifies which tensor is
//             pred_x and which is pred_y by matching the last dimension
//             against input_width/input_height * simcc_split_ratio from the
//             options. If both tensors match equally well (ambiguous), the
//             order [pred_x, pred_y] is assumed.
//
// Output stream:
//   NORM_LANDMARKS – mediapipe::NormalizedLandmarkList (single list, one
//                    person), x/y in [0, 1] of the model-input crop,
//                    visibility = per-keypoint SimCC score, z = 0.
//
// Tracking-loss behaviour: this calculator ALWAYS emits the decoded landmark
// list, however weak the scores — weak frames carry low per-keypoint
// visibility instead of no packet, keeping downstream smoothing streams
// continuous. The drop/hold hysteresis (tracking lost only after
// ~max_hold_frames consecutive weak frames) is owned by
// LandmarksHoldCalculator downstream (see pose_estimation_rtmcc.pbtxt), which
// reads the same average per-keypoint visibility.
//
// Calculator options (dsail.TensorsToSimCCLandmarksCalculatorOptions):
//   num_keypoints             (int,   default 17)
//   simcc_split_ratio         (float, default 2.0)
//   input_width               (int,   default 192)
//   input_height              (int,   default 256)
//   min_avg_visibility        (float, default 0.0 — deprecated, inert)
//   confidence_window_radius  (int,   default 5)
//
// Example graph node:
//   node {
//     calculator: "TensorsToSimCCLandmarksCalculator"
//     input_stream: "TENSORS:simcc_tensors"
//     output_stream: "NORM_LANDMARKS:crop_landmarks"
//     node_options: {
//       [type.googleapis.com/dsail.TensorsToSimCCLandmarksCalculatorOptions] {
//         num_keypoints: 17
//         simcc_split_ratio: 2.0
//         input_width: 192
//         input_height: 256
//       }
//     }
//   }

#ifndef CUSTOM_CALCULATORS_POSE_INFERENCE_TENSORS_TO_SIMCC_LANDMARKS_CALCULATOR_H_
#define CUSTOM_CALCULATORS_POSE_INFERENCE_TENSORS_TO_SIMCC_LANDMARKS_CALCULATOR_H_

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

class TensorsToSimCCLandmarksCalculator : public mediapipe::CalculatorBase {
 public:
  TensorsToSimCCLandmarksCalculator() = default;
  ~TensorsToSimCCLandmarksCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);

  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;
  absl::Status Close(mediapipe::CalculatorContext* cc) override;

 private:
  int num_keypoints_ = 17;
  float simcc_split_ratio_ = 2.0f;
  int input_width_ = 192;
  int input_height_ = 256;
  int window_radius_ = 5;  // Bins either side of the argmax for confidence.
  float softmax_temperature_ = 1.0f;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSE_INFERENCE_TENSORS_TO_SIMCC_LANDMARKS_CALCULATOR_H_
