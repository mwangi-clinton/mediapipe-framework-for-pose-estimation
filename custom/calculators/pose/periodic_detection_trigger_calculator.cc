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

#include "custom/calculators/pose/periodic_detection_trigger_calculator.h"

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/pose/periodic_detection_trigger_calculator.pb.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/rect.pb.h"

namespace dsail {

namespace {
constexpr char kNormRectTag[] = "NORM_RECT";
constexpr char kTickTag[] = "TICK";
constexpr char kAllowDetectionTag[] = "ALLOW_DETECTION";
}  // namespace

REGISTER_CALCULATOR(PeriodicDetectionTriggerCalculator);

absl::Status PeriodicDetectionTriggerCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kNormRectTag).Set<mediapipe::NormalizedRect>();
  cc->Inputs().Tag(kTickTag).SetAny();
  cc->Outputs().Tag(kAllowDetectionTag).Set<bool>();
  return absl::OkStatus();
}

absl::Status PeriodicDetectionTriggerCalculator::Open(
    mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  const auto& options =
      cc->Options<PeriodicDetectionTriggerCalculatorOptions>();
  if (options.has_redetect_interval_frames()) {
    redetect_interval_frames_ = options.redetect_interval_frames();
  }
  frames_since_detection_ = 0;

  ABSL_LOG(INFO) << "PeriodicDetectionTriggerCalculator::Open — "
                 << "redetect_interval_frames=" << redetect_interval_frames_;
  return absl::OkStatus();
}

absl::Status PeriodicDetectionTriggerCalculator::Process(
    mediapipe::CalculatorContext* cc) {
  if (cc->Inputs().Tag(kTickTag).IsEmpty()) {
    return absl::OkStatus();
  }

  const bool has_prev_rect = !cc->Inputs().Tag(kNormRectTag).IsEmpty();
  bool allow_detection = !has_prev_rect;
  if (!allow_detection && redetect_interval_frames_ >= 0 &&
      frames_since_detection_ >= redetect_interval_frames_) {
    allow_detection = true;
  }

  frames_since_detection_ =
      allow_detection ? 0 : (frames_since_detection_ + 1);

  cc->Outputs()
      .Tag(kAllowDetectionTag)
      .AddPacket(
          mediapipe::MakePacket<bool>(allow_detection).At(cc->InputTimestamp()));
  return absl::OkStatus();
}

}  // namespace dsail
