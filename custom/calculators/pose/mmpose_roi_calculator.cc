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

#include "absl/log/absl_log.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"
#include <algorithm>
#include <utility>

namespace dsail {

namespace {
constexpr char kNormLandmarksTag[] = "NORM_LANDMARKS";
constexpr char kNormRectTag[] = "NORM_RECT";
constexpr char kImageSizeTag[] = "IMAGE_SIZE";
}  // namespace

// MMPoseRoiCalculator
//
// Computes a tracking ROI from landmarks exactly as MMPose does:
// 1. Computes the tight bounding box of confident keypoints (visibility > threshold).
// 2. Forces the bounding box to a target aspect ratio (default 3:4) by expanding the shorter dimension.
// 3. Applies a padding scale factor (default 1.25x).
//
// If NORM_RECT is provided instead of NORM_LANDMARKS (e.g. for detector outputs),
// it applies the same aspect ratio enforcement and padding to the existing rect.
class MMPoseRoiCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    if (cc->Inputs().HasTag(kNormLandmarksTag)) {
      cc->Inputs().Tag(kNormLandmarksTag).Set<mediapipe::NormalizedLandmarkList>();
    }
    if (cc->Inputs().HasTag(kNormRectTag)) {
      cc->Inputs().Tag(kNormRectTag).Set<mediapipe::NormalizedRect>();
    }
    RET_CHECK(cc->Inputs().HasTag(kNormLandmarksTag) || cc->Inputs().HasTag(kNormRectTag))
        << "Must provide either NORM_LANDMARKS or NORM_RECT.";
        
    cc->Inputs().Tag(kImageSizeTag).Set<std::pair<int, int>>();
    cc->Outputs().Tag(kNormRectTag).Set<mediapipe::NormalizedRect>();
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    cc->SetOffset(mediapipe::TimestampDiff(0));
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag(kImageSizeTag).IsEmpty()) {
      return absl::OkStatus();
    }
    const auto& image_size = cc->Inputs().Tag(kImageSizeTag).Get<std::pair<int, int>>();
    const int img_width = image_size.first;
    const int img_height = image_size.second;

    float cx, cy, w, h;
    
    // Hardcoded MMPose config for efficientnet_rtmcc_pose: 192x256 (3:4), pad 1.25.
    const float target_aspect_ratio = 192.0f / 256.0f; // 0.75
    const float scale_padding = 1.25f;

    if (cc->Inputs().HasTag(kNormLandmarksTag) && !cc->Inputs().Tag(kNormLandmarksTag).IsEmpty()) {
      const auto& landmarks = cc->Inputs().Tag(kNormLandmarksTag).Get<mediapipe::NormalizedLandmarkList>();
      float min_x = 1e6, max_x = -1e6, min_y = 1e6, max_y = -1e6;
      int valid_count = 0;
      
      for (const auto& lm : landmarks.landmark()) {
        if (lm.visibility() > 0.1f) {
          float px = lm.x() * img_width;
          float py = lm.y() * img_height;
          min_x = std::min(min_x, px);
          max_x = std::max(max_x, px);
          min_y = std::min(min_y, py);
          max_y = std::max(max_y, py);
          valid_count++;
        }
      }
      
      if (valid_count == 0) {
        // Fallback to all keypoints if none are confident
        for (const auto& lm : landmarks.landmark()) {
          float px = lm.x() * img_width;
          float py = lm.y() * img_height;
          min_x = std::min(min_x, px);
          max_x = std::max(max_x, px);
          min_y = std::min(min_y, py);
          max_y = std::max(max_y, py);
        }
      }
      
      w = max_x - min_x;
      h = max_y - min_y;
      cx = min_x + w * 0.5f;
      cy = min_y + h * 0.5f;
      
    } else if (cc->Inputs().HasTag(kNormRectTag) && !cc->Inputs().Tag(kNormRectTag).IsEmpty()) {
      const auto& rect = cc->Inputs().Tag(kNormRectTag).Get<mediapipe::NormalizedRect>();
      cx = rect.x_center() * img_width;
      cy = rect.y_center() * img_height;
      w = rect.width() * img_width;
      h = rect.height() * img_height;
    } else {
      return absl::OkStatus();
    }

    // MMPose forces the aspect ratio by taking the maximum scaled side
    // so that the tight box fits entirely inside the new aspect-corrected box.
    float current_aspect = w / std::max(h, 1e-6f);
    
    float new_w, new_h;
    if (current_aspect > target_aspect_ratio) {
      new_w = w;
      new_h = w / target_aspect_ratio;
    } else {
      new_h = h;
      new_w = h * target_aspect_ratio;
    }

    // Apply padding
    new_w *= scale_padding;
    new_h *= scale_padding;

    auto out_rect = std::make_unique<mediapipe::NormalizedRect>();
    out_rect->set_x_center(cx / img_width);
    out_rect->set_y_center(cy / img_height);
    out_rect->set_width(new_w / img_width);
    out_rect->set_height(new_h / img_height);
    out_rect->set_rotation(0.0f); // RTMPose assumes upright box

    cc->Outputs().Tag(kNormRectTag).Add(out_rect.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(MMPoseRoiCalculator);

}  // namespace dsail
