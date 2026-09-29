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

constexpr float kDefaultScoreThreshold = 0.3f;
constexpr float kDefaultIouThreshold = 0.65f;
constexpr int kDefaultMaxDetections = 10;

// RTMDet prior (anchor) for one grid cell: {cx, cy, stride}.
struct Prior {
  float cx, cy, stride;
};

// Build RTMDet grid priors for a given img_size and stride.
// For img_size=320 and strides [8,16,32]:
//   stride 8  → 40×40 = 1600 priors
//   stride 16 → 20×20 =  400 priors
//   stride 32 → 10×10 =  100 priors
//   total = 2100 priors
std::vector<Prior> BuildRTMDetPriors(int img_size,
                                     const std::vector<int>& strides = {8, 16, 32}) {
  std::vector<Prior> priors;
  for (int stride : strides) {
    const int grid = img_size / stride;
    for (int row = 0; row < grid; ++row) {
      for (int col = 0; col < grid; ++col) {
        // Cell center in pixel coordinates (0.5 offset = RTMDet convention)
        priors.push_back({(col + 0.5f) * stride,
                          (row + 0.5f) * stride,
                          static_cast<float>(stride)});
      }
    }
  }
  return priors;
}

struct BoxCandidate {
  float xmin = 0.0f;
  float ymin = 0.0f;
  float xmax = 0.0f;
  float ymax = 0.0f;
  float score = 0.0f;
  int class_id = 0;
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

    // Build RTMDet priors for 320x320 input (strides 8/16/32).
    // These replace the 4x GATHER ops that were removed from the TFLite model.
    // Computed once here at graph startup; costs ~0 ms at inference time.
    priors_ = BuildRTMDetPriors(320, {8, 16, 32});
    img_size_ = 320.0f;

    ABSL_LOG(INFO) << "GolfPoseDetectorPostprocessing: score_threshold="
                   << score_threshold_ << ", iou_threshold=" << iou_threshold_
                   << ", num_priors=" << priors_.size()
                   << " (anchor decoding moved from TFLite model to C++)";
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag(kTensorsTag).IsEmpty() || cc->Inputs().Tag(kPadInfoTag).IsEmpty()) {
      return absl::OkStatus();
    }

    const auto& tensors = cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();
    const auto& pad_info = cc->Inputs().Tag(kPadInfoTag).Get<LetterboxPaddingInfo>();

    if (tensors.size() < 2) {
      return absl::InvalidArgumentError("Expected at least 2 output tensors (cls_scores, bbox_preds).");
    }

    // New model outputs:
    //   cls_scores: [1, N, C]  sigmoid scores
    //   bbox_preds: [1, N, 4]  raw stride-normalized ltrb (NOT pre-decoded)
    // Locate by last dimension: 4 = bbox_preds, C (1 or 2) = cls_scores.
    const mediapipe::Tensor* bbox_tensor = nullptr;
    const mediapipe::Tensor* scores_tensor = nullptr;

    for (const auto& t : tensors) {
      const auto& shape = t.shape();
      if (!shape.dims.empty() && shape.dims.back() == 4) {
        bbox_tensor = &t;
      } else {
        scores_tensor = &t;
      }
    }

    if (!bbox_tensor || !scores_tensor) {
      bbox_tensor = &tensors[0];
      scores_tensor = &tensors[1];
    }

    auto bbox_view = bbox_tensor->GetCpuReadView();
    auto scores_view = scores_tensor->GetCpuReadView();
    const float* bbox_data = bbox_view.buffer<float>();
    const float* scores_data = scores_view.buffer<float>();

    const int num_anchors = bbox_tensor->shape().dims[1];
    const int num_classes = scores_tensor->shape().dims.back();
    std::vector<BoxCandidate> candidates;
    candidates.reserve(64);

    const float orig_w = static_cast<float>(pad_info.orig_width);
    const float orig_h = static_cast<float>(pad_info.orig_height);
    const float scale = pad_info.scale;
    const float pad_x = pad_info.pad_x;
    const float pad_y = pad_info.pad_y;

    // RTMDet anchor decoding (moved from TFLite model to here).
    // bbox_preds[i] = [left, top, right, bottom] in stride units.
    // Decoded box (in letterbox pixel space):
    //   xmin_px = prior.cx - left  * prior.stride
    //   ymin_px = prior.cy - top   * prior.stride
    //   xmax_px = prior.cx + right * prior.stride
    //   ymax_px = prior.cy + bottom* prior.stride
    // Then un-letterbox and normalize to [0,1] relative to original image.
    for (int i = 0; i < num_anchors; ++i) {
      float max_score = 0.0f;
      int max_class_id = 0;
      for (int c = 0; c < num_classes; ++c) {
        float s = scores_data[i * num_classes + c];
        if (s > max_score) { max_score = s; max_class_id = c; }
      }
      if (max_score < score_threshold_) continue;

      const Prior& p = priors_[i];
      const float left   = bbox_data[i * 4 + 0] * p.stride;
      const float top    = bbox_data[i * 4 + 1] * p.stride;
      const float right  = bbox_data[i * 4 + 2] * p.stride;
      const float bottom = bbox_data[i * 4 + 3] * p.stride;

      // Pixel coordinates in the letterboxed 320x320 image
      const float px_xmin = p.cx - left;
      const float px_ymin = p.cy - top;
      const float px_xmax = p.cx + right;
      const float px_ymax = p.cy + bottom;

      // Remove letterbox padding and map back to original image coordinates
      const float unpad_xmin = (px_xmin - pad_x) / scale;
      const float unpad_ymin = (px_ymin - pad_y) / scale;
      const float unpad_xmax = (px_xmax - pad_x) / scale;
      const float unpad_ymax = (px_ymax - pad_y) / scale;

      BoxCandidate cand;
      cand.xmin = std::max(0.0f, std::min(1.0f, unpad_xmin / orig_w));
      cand.ymin = std::max(0.0f, std::min(1.0f, unpad_ymin / orig_h));
      cand.xmax = std::max(0.0f, std::min(1.0f, unpad_xmax / orig_w));
      cand.ymax = std::max(0.0f, std::min(1.0f, unpad_ymax / orig_h));
      cand.score = max_score;
      cand.class_id = max_class_id;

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
      det.add_label(res.class_id == 1 ? "club" : "golfer");
      det.add_label_id(res.class_id);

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
  // RTMDet anchor priors (cx, cy, stride) — one per anchor/detection slot.
  // Built once in Open() to replace the 4× GATHER ops removed from the model.
  std::vector<Prior> priors_;
  float img_size_ = 320.0f;
};

REGISTER_CALCULATOR(GolfPoseDetectorPostprocessingCalculator);

}  // namespace dsail
