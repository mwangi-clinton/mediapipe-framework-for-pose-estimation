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

#include "custom/calculators/pose/roi_reconcile_calculator.h"

#include <algorithm>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/pose/roi_reconcile_calculator.pb.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/rect.pb.h"

namespace dsail {

namespace {
constexpr char kDetectionRectTag[] = "DETECTION_RECT";
constexpr char kDetectionRanTag[] = "DETECTION_RAN";
constexpr char kPrevRectTag[] = "PREV_RECT";
constexpr char kNormRectTag[] = "NORM_RECT";

float ComputeNormRectIoU(const mediapipe::NormalizedRect& a,
                         const mediapipe::NormalizedRect& b) {
  const float ax1 = a.x_center() - a.width() * 0.5f;
  const float ay1 = a.y_center() - a.height() * 0.5f;
  const float ax2 = a.x_center() + a.width() * 0.5f;
  const float ay2 = a.y_center() + a.height() * 0.5f;

  const float bx1 = b.x_center() - b.width() * 0.5f;
  const float by1 = b.y_center() - b.height() * 0.5f;
  const float bx2 = b.x_center() + b.width() * 0.5f;
  const float by2 = b.y_center() + b.height() * 0.5f;

  const float ix1 = std::max(ax1, bx1);
  const float iy1 = std::max(ay1, by1);
  const float ix2 = std::min(ax2, bx2);
  const float iy2 = std::min(ay2, by2);

  const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
  const float area_a = std::max(0.0f, a.width()) * std::max(0.0f, a.height());
  const float area_b = std::max(0.0f, b.width()) * std::max(0.0f, b.height());
  const float union_area = area_a + area_b - inter;
  return union_area > 1e-6f ? (inter / union_area) : 0.0f;
}
}  // namespace

REGISTER_CALCULATOR(RoiReconcileCalculator);

absl::Status RoiReconcileCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kDetectionRectTag).Set<mediapipe::NormalizedRect>();
  cc->Inputs().Tag(kDetectionRanTag).Set<bool>();
  cc->Inputs().Tag(kPrevRectTag).Set<mediapipe::NormalizedRect>();
  cc->Outputs().Tag(kNormRectTag).Set<mediapipe::NormalizedRect>();
  return absl::OkStatus();
}

absl::Status RoiReconcileCalculator::Open(mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  const auto& options = cc->Options<RoiReconcileCalculatorOptions>();
  if (options.has_min_iou_threshold()) {
    min_iou_threshold_ = options.min_iou_threshold();
  }
  ABSL_LOG(INFO) << "RoiReconcileCalculator::Open — min_iou_threshold="
                 << min_iou_threshold_;
  return absl::OkStatus();
}

absl::Status RoiReconcileCalculator::Process(mediapipe::CalculatorContext* cc) {
  if (cc->Inputs().Tag(kDetectionRanTag).IsEmpty()) {
    return absl::OkStatus();
  }

  const bool detection_ran = cc->Inputs().Tag(kDetectionRanTag).Get<bool>();
  const auto& det_in = cc->Inputs().Tag(kDetectionRectTag);
  const auto& prev_in = cc->Inputs().Tag(kPrevRectTag);

  if (detection_ran) {
    if (det_in.IsEmpty()) {
      // Detector ran and saw nobody — emit nothing so pose inference is
      // skipped and any stale tracking ROI clears immediately.
      return absl::OkStatus();
    }
    if (!prev_in.IsEmpty()) {
      const float iou = ComputeNormRectIoU(
          det_in.Get<mediapipe::NormalizedRect>(),
          prev_in.Get<mediapipe::NormalizedRect>());
      if (iou < min_iou_threshold_) {
        ABSL_DLOG(INFO) << "RoiReconcileCalculator: keyframe re-acquired ROI "
                        << "(IoU=" << iou << " < " << min_iou_threshold_ << ")";
      }
    }
    cc->Outputs().Tag(kNormRectTag).AddPacket(det_in.Value());
    return absl::OkStatus();
  }

  if (!prev_in.IsEmpty()) {
    cc->Outputs().Tag(kNormRectTag).AddPacket(prev_in.Value());
  }
  return absl::OkStatus();
}

}  // namespace dsail
