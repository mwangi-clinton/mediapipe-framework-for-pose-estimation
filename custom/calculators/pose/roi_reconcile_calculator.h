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

#ifndef CUSTOM_CALCULATORS_POSE_ROI_RECONCILE_CALCULATOR_H_
#define CUSTOM_CALCULATORS_POSE_ROI_RECONCILE_CALCULATOR_H_

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

// Arbitrates between DETECTION_RECT (from the person detector) and PREV_RECT
// (from the previous frame's landmarks) using DETECTION_RAN:
//   - If DETECTION_RAN is true and DETECTION_RECT is present: emits
//     DETECTION_RECT (snapping the tracked ROI back to ground truth).
//   - If DETECTION_RAN is true and DETECTION_RECT is empty: emits nothing
//     (person is absent, preventing stale PREV_RECT wall-lock).
//   - If DETECTION_RAN is false: emits PREV_RECT if present.
class RoiReconcileCalculator : public mediapipe::CalculatorBase {
 public:
  RoiReconcileCalculator() = default;
  ~RoiReconcileCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);

  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;

 private:
  float min_iou_threshold_ = 0.25f;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSE_ROI_RECONCILE_CALCULATOR_H_
