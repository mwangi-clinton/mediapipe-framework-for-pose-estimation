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

#include "custom/calculators/pose/landmarks_hold_calculator.h"

#include <memory>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/pose/landmarks_hold_calculator.pb.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

namespace {
constexpr char kNormLandmarksTag[] = "NORM_LANDMARKS";
constexpr char kTickTag[] = "TICK";
}  // namespace

REGISTER_CALCULATOR(LandmarksHoldCalculator);

absl::Status LandmarksHoldCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kNormLandmarksTag).Set<mediapipe::NormalizedLandmarkList>();
  cc->Inputs().Tag(kTickTag).SetAny();
  cc->Outputs()
      .Tag(kNormLandmarksTag)
      .Set<mediapipe::NormalizedLandmarkList>();
  return absl::OkStatus();
}

absl::Status LandmarksHoldCalculator::Open(mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  const auto& options = cc->Options<LandmarksHoldCalculatorOptions>();
  if (options.has_max_hold_frames()) {
    max_hold_frames_ = options.max_hold_frames();
  }
  if (options.has_enter_threshold()) {
    enter_threshold_ = options.enter_threshold();
  }
  if (options.has_exit_threshold()) {
    exit_threshold_ = options.exit_threshold();
  }
  RET_CHECK_GT(max_hold_frames_, 0);
  RET_CHECK_LE(exit_threshold_, enter_threshold_)
      << "exit_threshold must not exceed enter_threshold.";

  ABSL_LOG(INFO) << "LandmarksHoldCalculator::Open — "
                 << "max_hold_frames=" << max_hold_frames_
                 << " enter_threshold=" << enter_threshold_
                 << " exit_threshold=" << exit_threshold_;
  return absl::OkStatus();
}

absl::Status LandmarksHoldCalculator::Process(mediapipe::CalculatorContext* cc) {
  // TICK carries a packet every frame, so Process runs per frame even when
  // NORM_LANDMARKS is empty.
  const auto& in = cc->Inputs().Tag(kNormLandmarksTag);
  if (!in.IsEmpty()) {
    const auto& landmarks = in.Get<mediapipe::NormalizedLandmarkList>();
    float score_sum = 0.0f;
    for (const auto& lm : landmarks.landmark()) {
      score_sum += lm.visibility();
    }
    const float avg_score =
        landmarks.landmark_size() > 0 ? score_sum / landmarks.landmark_size()
                                      : 0.0f;

    if (tracking_alive_ ? avg_score >= exit_threshold_
                        : avg_score >= enter_threshold_) {
      tracking_alive_ = true;
      held_frames_ = 0;
      last_good_ = landmarks;
      cc->Outputs().Tag(kNormLandmarksTag).AddPacket(in.Value());
      return absl::OkStatus();
    }
  }

  // Miss: input empty, or unconfident.
  if (tracking_alive_ && held_frames_ < max_hold_frames_) {
    ++held_frames_;
    auto held = std::make_unique<mediapipe::NormalizedLandmarkList>(last_good_);
    cc->Outputs()
        .Tag(kNormLandmarksTag)
        .Add(held.release(), cc->InputTimestamp());
    ABSL_DLOG(INFO) << "LandmarksHoldCalculator: holding frame " << held_frames_
                    << " of " << max_hold_frames_ << ".";
    return absl::OkStatus();
  }

  if (tracking_alive_) {
    ABSL_DLOG(INFO) << "LandmarksHoldCalculator: max_hold_frames reached, "
                       "tracking reset (detector will re-run).";
  }
  tracking_alive_ = false;
  held_frames_ = 0;
  last_good_.Clear();
  return absl::OkStatus();
}

absl::Status LandmarksHoldCalculator::Close(mediapipe::CalculatorContext* cc) {
  ABSL_LOG(INFO) << "LandmarksHoldCalculator::Close";
  return absl::OkStatus();
}

}  // namespace dsail
