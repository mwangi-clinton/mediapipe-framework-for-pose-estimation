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

#ifndef CUSTOM_CALCULATORS_POSE_PERIODIC_DETECTION_TRIGGER_CALCULATOR_H_
#define CUSTOM_CALCULATORS_POSE_PERIODIC_DETECTION_TRIGGER_CALCULATOR_H_

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

// Emits a per-frame boolean ALLOW_DETECTION gate signal that triggers the
// person detector on frame 0, on tracking loss (NORM_RECT empty), and every
// `redetect_interval_frames` frames while tracking is active.
class PeriodicDetectionTriggerCalculator : public mediapipe::CalculatorBase {
 public:
  PeriodicDetectionTriggerCalculator() = default;
  ~PeriodicDetectionTriggerCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc);

  absl::Status Open(mediapipe::CalculatorContext* cc) override;
  absl::Status Process(mediapipe::CalculatorContext* cc) override;

 private:
  int redetect_interval_frames_ = 15;
  int frames_since_detection_ = 0;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSE_PERIODIC_DETECTION_TRIGGER_CALCULATOR_H_
