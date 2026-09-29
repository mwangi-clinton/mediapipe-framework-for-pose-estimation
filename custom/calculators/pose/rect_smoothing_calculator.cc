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
// RectSmoothingCalculator
// ───────────────────────
// Temporally smooths a NormalizedRect with One Euro filters to reduce crop
// jitter when the tracking ROI is rebuilt from per-frame landmarks.
//
// Each of x_center, y_center, width, height and rotation gets its own
// mediapipe::OneEuroFilter instance (mediapipe/util/filtering). The filter
// parameters are taken from mediapipe.LandmarksSmoothingCalculatorOptions
// (only the one_euro_filter branch is supported), matching the options used
// by LandmarksSmoothingCalculator so both stages can be tuned alike.
//
// If the input is empty at a timestamp, nothing is emitted and the filters
// are reset (a missing ROI means tracking was reset and the next ROI comes
// from a fresh detection, which should not be blended with stale state).
//
// Input stream:
//   NORM_RECT – mediapipe::NormalizedRect.
//
// Output stream:
//   NORM_RECT – mediapipe::NormalizedRect (smoothed).
//
// Example graph node:
//   node {
//     calculator: "RectSmoothingCalculator"
//     input_stream: "NORM_RECT:pose_rect"
//     output_stream: "NORM_RECT:smoothed_pose_rect"
//     options: {
//       [mediapipe.LandmarksSmoothingCalculatorOptions.ext] {
//         one_euro_filter { min_cutoff: 1.0 beta: 10.0 derivate_cutoff: 1.0 }
//       }
//     }
//   }

#include <array>
#include <memory>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/time/time.h"
#include "mediapipe/calculators/util/landmarks_smoothing_calculator.pb.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"
#include "mediapipe/util/filtering/one_euro_filter.h"

namespace dsail {

namespace {
constexpr char kNormRectTag[] = "NORM_RECT";
constexpr int kNumRectFields = 5;  // x_center, y_center, width, height, rot.
}  // namespace

class RectSmoothingCalculator : public mediapipe::CalculatorBase {
 public:
  RectSmoothingCalculator() = default;
  ~RectSmoothingCalculator() override = default;

  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag(kNormRectTag).Set<mediapipe::NormalizedRect>();
    cc->Outputs().Tag(kNormRectTag).Set<mediapipe::NormalizedRect>();
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    cc->SetOffset(mediapipe::TimestampDiff(0));

    const auto& options =
        cc->Options<mediapipe::LandmarksSmoothingCalculatorOptions>();
    RET_CHECK(options.has_one_euro_filter())
        << "RectSmoothingCalculator only supports the one_euro_filter branch "
           "of LandmarksSmoothingCalculatorOptions.";
    options_ = options.one_euro_filter();
    ABSL_RETURN_IF_ERROR(ResetFilters());

    ABSL_LOG(INFO) << "RectSmoothingCalculator::Open — frequency="
                   << options_.frequency() << " min_cutoff="
                   << options_.min_cutoff() << " beta=" << options_.beta()
                   << " derivate_cutoff=" << options_.derivate_cutoff();
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag(kNormRectTag).IsEmpty()) {
      // Tracking was reset; drop stale filter state so the next detection is
      // not blended with the old ROI.
      ABSL_RETURN_IF_ERROR(ResetFilters());
      return absl::OkStatus();
    }

    const auto& rect =
        cc->Inputs().Tag(kNormRectTag).Get<mediapipe::NormalizedRect>();
    const absl::Duration timestamp =
        absl::Microseconds(cc->InputTimestamp().Microseconds());
    const std::array<double, kNumRectFields> values = {
        rect.x_center(), rect.y_center(), rect.width(), rect.height(),
        rect.rotation()};

    auto smoothed = std::make_unique<mediapipe::NormalizedRect>(rect);
    std::array<double, kNumRectFields> out;
    for (int i = 0; i < kNumRectFields; ++i) {
      out[i] = filters_[i]->Apply(timestamp, values[i],
                                  /*value_scale=*/1.0, /*beta_scale=*/1.0);
    }
    smoothed->set_x_center(out[0]);
    smoothed->set_y_center(out[1]);
    smoothed->set_width(out[2]);
    smoothed->set_height(out[3]);
    smoothed->set_rotation(out[4]);

    cc->Outputs()
        .Tag(kNormRectTag)
        .Add(smoothed.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }

  absl::Status Close(mediapipe::CalculatorContext* cc) override {
    ABSL_LOG(INFO) << "RectSmoothingCalculator::Close";
    return absl::OkStatus();
  }

 private:
  absl::Status ResetFilters() {
    for (auto& filter : filters_) {
      auto created = mediapipe::OneEuroFilter::Create(
          options_.frequency(), options_.min_cutoff(), options_.beta(),
          options_.derivate_cutoff());
      RET_CHECK(created.ok());
      filter = std::make_unique<mediapipe::OneEuroFilter>(*std::move(created));
    }
    return absl::OkStatus();
  }

  mediapipe::LandmarksSmoothingCalculatorOptions::OneEuroFilter options_;
  std::array<std::unique_ptr<mediapipe::OneEuroFilter>, kNumRectFields>
      filters_;
};

REGISTER_CALCULATOR(RectSmoothingCalculator);

}  // namespace dsail
