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

#ifndef CUSTOM_CALCULATORS_GOLFPOSE_DEKR_HEATMAP_DECODING_CALCULATOR_H_
#define CUSTOM_CALCULATORS_GOLFPOSE_DEKR_HEATMAP_DECODING_CALCULATOR_H_

// DekrHeatmapDecodingCalculator
// ─────────────────────────────
// Lightweight heatmap → NormalizedLandmarkList decoder for DEKR bottom-up
// pose estimation models (golfpose_person_dekr / golfpose_club_dekr).
//
// The DEKR TFLite model emits TWO tensors per inference:
//   [0] heatmaps      [1, K, Hm, Wm]  — per-joint confidence maps (sigmoid)
//   [1] displacements [1, K*2, Hm, Wm] — offset fields (not used here;
//                                         reserved for full SPR grouping)
//
// This calculator implements a FAST single-person argmax decoder:
//   1. For each joint k, find the (row, col) of the maximum value in the
//      Hm × Wm heatmap.
//   2. Apply a 3×3 Gaussian-offset refinement (sub-pixel peak).
//   3. Map grid coords back to normalised image coordinates [0, 1].
//   4. Threshold by confidence; invisible joints are emitted with
//      visibility = 0 at (0, 0).
//
// This is intentionally simple — it is designed for scenes with ONE golfer
// and ONE club in frame (which covers the primary GolfPose use-case).  A
// full multi-person SPR grouping decoder can replace this later without
// changing the graph topology.
//
// I/O streams
// ───────────
//  Inputs
//    TENSORS  : std::vector<mediapipe::Tensor>
//                 tensors[0] → heatmaps      [1, K, Hm, Wm]
//                 tensors[1] → displacements [1, K*2, Hm, Wm]  (read but
//                                                                 not used)
//  Outputs
//    POSE_LANDMARKS : std::vector<mediapipe::NormalizedLandmarkList>
//                       One list per detected person/object.
//                       For the single-person decoder this is always a
//                       vector of size 1.
//
// Node options (inline defaults — no proto needed)
// ─────────────────────────────────────────────────
//   score_threshold   (float, default 0.1)  — joints below this are invisible
//   gaussian_kernel   (int,   default 3)    — sub-pixel refinement window
//   max_instances     (int,   default 1)    — reserved; currently always 1
//
// Example graph node
// ──────────────────
//   node {
//     calculator: "DekrHeatmapDecodingCalculator"
//     input_stream:  "TENSORS:person_heatmap_tensors"
//     output_stream: "POSE_LANDMARKS:person_pose_landmarks"
//     options {
//       [dsail.DekrHeatmapDecodingCalculatorOptions.ext] {
//         score_threshold: 0.1
//       }
//     }
//   }

#include "absl/status/status.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"

namespace dsail {

class DekrHeatmapDecodingCalculator : public mediapipe::CalculatorBase {
 public:
  DekrHeatmapDecodingCalculator() = default;
  ~DekrHeatmapDecodingCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);
  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;
  absl::Status Close(mediapipe::CalculatorContext* cc) override;

 private:
  // Options (hard-coded defaults; extend to proto when needed).
  float score_threshold_ = 0.1f;
  int   gaussian_kernel_ = 3;   // must be odd; used for sub-pixel refinement
  int   max_instances_   = 1;   // reserved for future multi-instance decoding
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_GOLFPOSE_DEKR_HEATMAP_DECODING_CALCULATOR_H_
