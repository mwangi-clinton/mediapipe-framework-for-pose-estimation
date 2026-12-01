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
// LandmarksHoldCalculator
// ───────────────────────
// Bridges short landmark dropouts in a top-down pose tracking pipeline.
//
// Pose decoders (e.g. TensorsToSimCCLandmarksCalculator) produce no landmarks
// when the person is briefly occluded or the crop degrades. Without this
// calculator a single missing frame starves the ROI-from-landmarks loopback,
// the person detector re-runs, and the rendered skeleton flickers off and on.
//
// Behavior per frame (TICK guarantees one Process call per frame):
//   - Input non-empty with avg visibility >= enter_threshold: tracking becomes
//     (or stays) alive; the landmarks pass through, are cached as the last
//     good list, and the hold counter resets.
//   - Tracking alive and input empty, or avg visibility < exit_threshold
//     (hysteresis): the cached last-good list is re-emitted at the current
//     timestamp while the hold counter is below max_hold_frames.
//   - After max_hold_frames consecutive misses: nothing is emitted, tracking
//     is declared dead, and downstream the person detector re-runs.
//   - Tracking not alive and input missing/unconfident: nothing is emitted.
//
// Input streams:
//   NORM_LANDMARKS – mediapipe::NormalizedLandmarkList; may be empty/missing.
//   TICK           – any stream guaranteed to carry a packet every frame
//                    (e.g. the throttled camera frames), used as the liveness
//                    signal and output timestamp source.
//
// Output stream:
//   NORM_LANDMARKS – mediapipe::NormalizedLandmarkList.
//
// Calculator options (dsail.LandmarksHoldCalculatorOptions):
//   max_hold_frames (int,   default 5)
//   enter_threshold (float, default 0.3)
//   exit_threshold  (float, default 0.15)
//
// Example graph node:
//   node {
//     calculator: "LandmarksHoldCalculator"
//     input_stream: "NORM_LANDMARKS:smoothed_landmarks"
//     input_stream: "TICK:throttled_input_video"
//     output_stream: "NORM_LANDMARKS:held_landmarks"
//     node_options: {
//       [type.googleapis.com/dsail.LandmarksHoldCalculatorOptions] {
//         max_hold_frames: 5
//       }
//     }
//   }

#ifndef CUSTOM_CALCULATORS_POSE_LANDMARKS_HOLD_CALCULATOR_H_
#define CUSTOM_CALCULATORS_POSE_LANDMARKS_HOLD_CALCULATOR_H_

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

class LandmarksHoldCalculator : public mediapipe::CalculatorBase {
 public:
  LandmarksHoldCalculator() = default;
  ~LandmarksHoldCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);

  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;
  absl::Status Close(mediapipe::CalculatorContext* cc) override;

 private:
  int max_hold_frames_ = 5;
  float enter_threshold_ = 0.3f;
  float exit_threshold_ = 0.15f;
  int top_k_keypoints_ = 0;

  bool tracking_alive_ = false;
  int held_frames_ = 0;
  mediapipe::NormalizedLandmarkList last_good_;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSE_LANDMARKS_HOLD_CALCULATOR_H_
