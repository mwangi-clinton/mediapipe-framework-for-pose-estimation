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
// Postprocessing calculator for the GolfPose YOLOX-S 2-class detector.
//
// Input tensors from the model:
//   boxes  [1, 8400, 4] — normalized (xmin, ymin, xmax, ymax) in [0, 1]
//                         relative to the 640×640 letterbox input
//   scores [1, 8400, 2] — per-anchor class scores:
//                           [:, :, 0] = person/golfer score
//                           [:, :, 1] = club score
//
// Outputs:
//   PERSON_DETECTIONS  — vector<mediapipe::Detection> for the golfer
//   CLUB_DETECTIONS    — vector<mediapipe::Detection> for the club
//   PERSON_NORM_RECTS  — vector<mediapipe::NormalizedRect> for the golfer
//   CLUB_NORM_RECTS    — vector<mediapipe::NormalizedRect> for the club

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
constexpr char kPersonDetectionsTag[] = "PERSON_DETECTIONS";
constexpr char kClubDetectionsTag[] = "CLUB_DETECTIONS";
constexpr char kPersonNormRectsTag[] = "PERSON_NORM_RECTS";
constexpr char kClubNormRectsTag[] = "CLUB_NORM_RECTS";

// Class indices in the 2cls model
constexpr int kPersonClassIdx = 0;
constexpr int kClubClassIdx = 1;
constexpr int kNumClasses = 2;

constexpr float kDefaultScoreThreshold = 0.001f;
constexpr float kDefaultIouThreshold = 0.65f;
constexpr int kDefaultMaxDetectionsPerClass = 10;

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

// Run NMS on a list of candidates, returns at most max_det results.
std::vector<BoxCandidate> RunNMS(std::vector<BoxCandidate> candidates,
                                 float iou_thr, int max_det) {
  std::sort(candidates.begin(), candidates.end(),
            [](const BoxCandidate& a, const BoxCandidate& b) {
              return a.score > b.score;
            });
  std::vector<BoxCandidate> results;
  std::vector<bool> suppressed(candidates.size(), false);
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (suppressed[i]) continue;
    results.push_back(candidates[i]);
    if (static_cast<int>(results.size()) >= max_det) break;
    for (size_t j = i + 1; j < candidates.size(); ++j) {
      if (!suppressed[j] &&
          ComputeIoU(candidates[i], candidates[j]) > iou_thr) {
        suppressed[j] = true;
      }
    }
  }
  return results;
}

// Build MediaPipe Detection + NormalizedRect from a BoxCandidate.
mediapipe::Detection MakeDetection(const BoxCandidate& b,
                                   const std::string& label,
                                   int label_id) {
  mediapipe::Detection det;
  det.add_score(b.score);
  det.add_label(label);
  det.add_label_id(label_id);
  auto* loc = det.mutable_location_data();
  loc->set_format(mediapipe::LocationData::RELATIVE_BOUNDING_BOX);
  auto* bb = loc->mutable_relative_bounding_box();
  bb->set_xmin(b.xmin);
  bb->set_ymin(b.ymin);
  bb->set_width(b.xmax - b.xmin);
  bb->set_height(b.ymax - b.ymin);
  return det;
}

mediapipe::NormalizedRect MakeNormRect(const BoxCandidate& b) {
  mediapipe::NormalizedRect rect;
  rect.set_x_center(b.xmin + (b.xmax - b.xmin) * 0.5f);
  rect.set_y_center(b.ymin + (b.ymax - b.ymin) * 0.5f);
  rect.set_width(b.xmax - b.xmin);
  rect.set_height(b.ymax - b.ymin);
  rect.set_rotation(0.0f);
  return rect;
}

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────

class GolfPoseDetector2clsPostprocessingCalculator
    : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
    cc->Inputs().Tag(kPadInfoTag).Set<LetterboxPaddingInfo>();
    cc->Outputs().Tag(kPersonDetectionsTag)
        .Set<std::vector<mediapipe::Detection>>();
    cc->Outputs().Tag(kClubDetectionsTag)
        .Set<std::vector<mediapipe::Detection>>();
    cc->Outputs().Tag(kPersonNormRectsTag)
        .Set<std::vector<mediapipe::NormalizedRect>>();
    cc->Outputs().Tag(kClubNormRectsTag)
        .Set<std::vector<mediapipe::NormalizedRect>>();
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    score_threshold_ = kDefaultScoreThreshold;
    iou_threshold_ = kDefaultIouThreshold;
    ABSL_LOG(INFO) << "GolfPoseDetector2clsPostprocessing: "
                   << "score_threshold=" << score_threshold_
                   << ", iou_threshold=" << iou_threshold_;
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag(kTensorsTag).IsEmpty() ||
        cc->Inputs().Tag(kPadInfoTag).IsEmpty()) {
      return absl::OkStatus();
    }

    const auto& tensors =
        cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();
    const auto& pad_info =
        cc->Inputs().Tag(kPadInfoTag).Get<LetterboxPaddingInfo>();

    if (tensors.size() < 2) {
      return absl::InvalidArgumentError(
          "2cls postprocessor expects 2 tensors: boxes [1,8400,4] and "
          "scores [1,8400,2].");
    }

    // Locate tensors by shape
    const mediapipe::Tensor* boxes_tensor = nullptr;
    const mediapipe::Tensor* scores_tensor = nullptr;
    for (const auto& t : tensors) {
      const auto& dims = t.shape().dims;
      if (!dims.empty() && dims.back() == 4) {
        boxes_tensor = &t;
      } else if (!dims.empty() && dims.back() == kNumClasses) {
        scores_tensor = &t;
      }
    }
    if (!boxes_tensor || !scores_tensor) {
      boxes_tensor  = &tensors[0];
      scores_tensor = &tensors[1];
    }

    auto boxes_view  = boxes_tensor->GetCpuReadView();
    auto scores_view = scores_tensor->GetCpuReadView();
    const float* boxes_data  = boxes_view.buffer<float>();
    const float* scores_data = scores_view.buffer<float>();

    const int num_anchors = boxes_tensor->shape().dims[1];

    const float orig_w  = static_cast<float>(pad_info.orig_width);
    const float orig_h  = static_cast<float>(pad_info.orig_height);
    const float target_w = static_cast<float>(pad_info.target_width);
    const float target_h = static_cast<float>(pad_info.target_height);
    const float scale   = pad_info.scale;
    const float pad_x   = pad_info.pad_x;
    const float pad_y   = pad_info.pad_y;

    // Collect per-class candidates
    std::vector<BoxCandidate> person_cands, club_cands;
    person_cands.reserve(64);
    club_cands.reserve(64);

    for (int i = 0; i < num_anchors; ++i) {
      // scores_data layout: [anchor0_cls0, anchor0_cls1, anchor1_cls0, ...]
      const float person_score = scores_data[i * kNumClasses + kPersonClassIdx];
      const float club_score   = scores_data[i * kNumClasses + kClubClassIdx];

      // Unpack box (normalized coords relative to 640×640 input)
      const float net_xmin = boxes_data[i * 4 + 0] * target_w;
      const float net_ymin = boxes_data[i * 4 + 1] * target_h;
      const float net_xmax = boxes_data[i * 4 + 2] * target_w;
      const float net_ymax = boxes_data[i * 4 + 3] * target_h;

      // Remove letterbox padding and normalize to original image
      BoxCandidate cand;
      cand.xmin = std::max(0.0f, std::min(1.0f, (net_xmin - pad_x) / scale / orig_w));
      cand.ymin = std::max(0.0f, std::min(1.0f, (net_ymin - pad_y) / scale / orig_h));
      cand.xmax = std::max(0.0f, std::min(1.0f, (net_xmax - pad_x) / scale / orig_w));
      cand.ymax = std::max(0.0f, std::min(1.0f, (net_ymax - pad_y) / scale / orig_h));

      if (cand.xmax <= cand.xmin || cand.ymax <= cand.ymin) continue;

      if (person_score >= score_threshold_) {
        cand.score = person_score;
        person_cands.push_back(cand);
      }
      if (club_score >= score_threshold_) {
        cand.score = club_score;
        club_cands.push_back(cand);
      }
    }

    // Per-class NMS
    auto person_results = RunNMS(person_cands, iou_threshold_,
                                 kDefaultMaxDetectionsPerClass);
    auto club_results   = RunNMS(club_cands, iou_threshold_,
                                 kDefaultMaxDetectionsPerClass);

    // Build output packets
    auto person_dets  = std::make_unique<std::vector<mediapipe::Detection>>();
    auto club_dets    = std::make_unique<std::vector<mediapipe::Detection>>();
    auto person_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
    auto club_rects   = std::make_unique<std::vector<mediapipe::NormalizedRect>>();

    for (const auto& b : person_results) {
      person_dets->push_back(MakeDetection(b, "golfer", kPersonClassIdx));
      person_rects->push_back(MakeNormRect(b));
    }
    for (const auto& b : club_results) {
      club_dets->push_back(MakeDetection(b, "club", kClubClassIdx));
      club_rects->push_back(MakeNormRect(b));
    }

    const auto ts = cc->InputTimestamp();
    cc->Outputs().Tag(kPersonDetectionsTag).Add(person_dets.release(), ts);
    cc->Outputs().Tag(kClubDetectionsTag).Add(club_dets.release(), ts);
    cc->Outputs().Tag(kPersonNormRectsTag).Add(person_rects.release(), ts);
    cc->Outputs().Tag(kClubNormRectsTag).Add(club_rects.release(), ts);

    return absl::OkStatus();
  }

 private:
  float score_threshold_ = kDefaultScoreThreshold;
  float iou_threshold_   = kDefaultIouThreshold;
};

REGISTER_CALCULATOR(GolfPoseDetector2clsPostprocessingCalculator);

}  // namespace dsail
