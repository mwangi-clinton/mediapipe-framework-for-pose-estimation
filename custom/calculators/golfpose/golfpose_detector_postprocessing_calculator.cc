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

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/golfpose/letterbox_padding_info.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/formats/tensor.h"

namespace dsail {

namespace {
constexpr char kTensorsTag[] = "TENSORS";
constexpr char kPadInfoTag[] = "PAD_INFO";
constexpr char kDetectionsTag[] = "DETECTIONS";
constexpr char kNormRectsTag[] = "NORM_RECTS";
constexpr char kScoreThresholdTag[] = "SCORE_THRESHOLD";
constexpr char kIouThresholdTag[] = "IOU_THRESHOLD";

constexpr float kDefaultScoreThreshold = 0.001f;
constexpr float kDefaultIouThreshold = 0.65f;
constexpr int kDefaultMaxDetections = 10;

struct BoxCandidate {
  float xmin = 0.0f;
  float ymin = 0.0f;
  float xmax = 0.0f;
  float ymax = 0.0f;
  float score = 0.0f;
  float area() const {
    return std::max(0.0f, xmax - xmin) * std::max(0.0f, ymax - ymin);
  }
};

float ComputeIoU(const BoxCandidate& a, const BoxCandidate& b) {
  const float x1 = std::max(a.xmin, b.xmin);
  const float y1 = std::max(a.ymin, b.ymin);
  const float x2 = std::min(a.xmax, b.xmax);
  const float y2 = std::min(a.ymax, b.ymax);

  const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
  const float union_area = a.area() + b.area() - inter;
  return (union_area > 0.0f) ? (inter / union_area) : 0.0f;
}

}  // namespace

class GolfPoseDetectorPostprocessingCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
    cc->Inputs().Tag(kPadInfoTag).Set<LetterboxPaddingInfo>();
    cc->Outputs().Tag(kDetectionsTag).Set<std::vector<mediapipe::Detection>>();
    cc->Outputs().Tag(kNormRectsTag).Set<std::vector<mediapipe::NormalizedRect>>();

    if (cc->InputSidePackets().HasTag(kScoreThresholdTag)) {
      cc->InputSidePackets().Tag(kScoreThresholdTag).Set<float>();
    }
    if (cc->InputSidePackets().HasTag(kIouThresholdTag)) {
      cc->InputSidePackets().Tag(kIouThresholdTag).Set<float>();
    }
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    score_threshold_ = kDefaultScoreThreshold;
    iou_threshold_ = kDefaultIouThreshold;

    if (cc->InputSidePackets().HasTag(kScoreThresholdTag)) {
      score_threshold_ = cc->InputSidePackets().Tag(kScoreThresholdTag).Get<float>();
    }
    if (cc->InputSidePackets().HasTag(kIouThresholdTag)) {
      iou_threshold_ = cc->InputSidePackets().Tag(kIouThresholdTag).Get<float>();
    }

    ABSL_LOG(INFO) << "GolfPoseDetectorPostprocessing: score_threshold="
                   << score_threshold_ << ", iou_threshold=" << iou_threshold_;
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag(kTensorsTag).IsEmpty() || cc->Inputs().Tag(kPadInfoTag).IsEmpty()) {
      return absl::OkStatus();
    }

    const auto& tensors = cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();
    const auto& pad_info = cc->Inputs().Tag(kPadInfoTag).Get<LetterboxPaddingInfo>();

    if (tensors.size() < 2) {
      return absl::InvalidArgumentError("Expected at least 2 output tensors (boxes, scores).");
    }

    // Locate boxes tensor [1, N, 4] and scores tensor [1, N, 1]
    const mediapipe::Tensor* boxes_tensor = nullptr;
    const mediapipe::Tensor* scores_tensor = nullptr;

    for (const auto& t : tensors) {
      const auto& shape = t.shape();
      if (!shape.dims.empty() && shape.dims.back() == 4) {
        boxes_tensor = &t;
      } else if (!shape.dims.empty() && shape.dims.back() == 1) {
        scores_tensor = &t;
      }
    }

    if (!boxes_tensor || !scores_tensor) {
      // Fallback by index 0 and 1
      boxes_tensor = &tensors[0];
      scores_tensor = &tensors[1];
    }

    auto boxes_view = boxes_tensor->GetCpuReadView();
    auto scores_view = scores_tensor->GetCpuReadView();
    const float* boxes_data = boxes_view.buffer<float>();
    const float* scores_data = scores_view.buffer<float>();

    const int num_anchors = boxes_tensor->shape().dims[1];
    std::vector<BoxCandidate> candidates;
    candidates.reserve(64);

    const float orig_w = static_cast<float>(pad_info.orig_width);
    const float orig_h = static_cast<float>(pad_info.orig_height);
    const float target_w = static_cast<float>(pad_info.target_width);
    const float target_h = static_cast<float>(pad_info.target_height);
    const float scale = pad_info.scale;
    const float pad_x = pad_info.pad_x;
    const float pad_y = pad_info.pad_y;

    for (int i = 0; i < num_anchors; ++i) {
      const float score = scores_data[i];
      if (score < score_threshold_) continue;

      // boxes_data format: normalized [xmin, ymin, xmax, ymax] in [0, 1] relative to 640x640
      const float net_xmin = boxes_data[i * 4 + 0] * target_w;
      const float net_ymin = boxes_data[i * 4 + 1] * target_h;
      const float net_xmax = boxes_data[i * 4 + 2] * target_w;
      const float net_ymax = boxes_data[i * 4 + 3] * target_h;

      // Unpad back to original camera coordinate space
      const float unpad_xmin = (net_xmin - pad_x) / scale;
      const float unpad_ymin = (net_ymin - pad_y) / scale;
      const float unpad_xmax = (net_xmax - pad_x) / scale;
      const float unpad_ymax = (net_ymax - pad_y) / scale;

      // Normalize to [0, 1] relative to original image size
      BoxCandidate cand;
      cand.xmin = std::max(0.0f, std::min(1.0f, unpad_xmin / orig_w));
      cand.ymin = std::max(0.0f, std::min(1.0f, unpad_ymin / orig_h));
      cand.xmax = std::max(0.0f, std::min(1.0f, unpad_xmax / orig_w));
      cand.ymax = std::max(0.0f, std::min(1.0f, unpad_ymax / orig_h));
      cand.score = score;

      if (cand.xmax > cand.xmin && cand.ymax > cand.ymin) {
        candidates.push_back(cand);
      }
    }

    // Sort candidates descending by score
    std::sort(candidates.begin(), candidates.end(),
              [](const BoxCandidate& a, const BoxCandidate& b) {
                return a.score > b.score;
              });

    // Non-Maximum Suppression (NMS)
    std::vector<BoxCandidate> nms_results;
    std::vector<bool> suppressed(candidates.size(), false);

    for (size_t i = 0; i < candidates.size(); ++i) {
      if (suppressed[i]) continue;
      nms_results.push_back(candidates[i]);
      if (static_cast<int>(nms_results.size()) >= kDefaultMaxDetections) break;

      for (size_t j = i + 1; j < candidates.size(); ++j) {
        if (!suppressed[j] && ComputeIoU(candidates[i], candidates[j]) > iou_threshold_) {
          suppressed[j] = true;
        }
      }
    }

    // Build output mediapipe::Detection and mediapipe::NormalizedRect packets
    auto detections = std::make_unique<std::vector<mediapipe::Detection>>();
    auto norm_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
    detections->reserve(nms_results.size());
    norm_rects->reserve(nms_results.size());

    for (const auto& res : nms_results) {
      const float width = res.xmax - res.xmin;
      const float height = res.ymax - res.ymin;

      mediapipe::Detection det;
      det.add_score(res.score);
      det.add_label("golfer");
      det.add_label_id(0);

      auto* loc = det.mutable_location_data();
      loc->set_format(mediapipe::LocationData::RELATIVE_BOUNDING_BOX);
      auto* bb = loc->mutable_relative_bounding_box();
      bb->set_xmin(res.xmin);
      bb->set_ymin(res.ymin);
      bb->set_width(width);
      bb->set_height(height);
      detections->push_back(det);

      mediapipe::NormalizedRect rect;
      rect.set_x_center(res.xmin + width * 0.5f);
      rect.set_y_center(res.ymin + height * 0.5f);
      rect.set_width(width);
      rect.set_height(height);
      rect.set_rotation(0.0f);
      norm_rects->push_back(rect);
    }

    cc->Outputs().Tag(kDetectionsTag).Add(detections.release(), cc->InputTimestamp());
    cc->Outputs().Tag(kNormRectsTag).Add(norm_rects.release(), cc->InputTimestamp());

    return absl::OkStatus();
  }

 private:
  float score_threshold_ = kDefaultScoreThreshold;
  float iou_threshold_ = kDefaultIouThreshold;
};

REGISTER_CALCULATOR(GolfPoseDetectorPostprocessingCalculator);

}  // namespace dsail
