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

#include "custom/calculators/pose_inference/tensors_to_heatmap_landmarks_calculator.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/pose_inference/tensors_to_heatmap_landmarks_calculator.pb.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

namespace {
constexpr char kTensorsTag[] = "TENSORS";
constexpr char kNormLandmarksTag[] = "NORM_LANDMARKS";

// 1D parabolic sub-pixel peak refinement around a discrete argmax with
// fallback to standard +-0.25 quarter-pixel shift.
float SubpixelOffset1D(float prev_val, float center_val, float next_val) {
  const float denom = 2.0f * (2.0f * center_val - prev_val - next_val);
  if (denom > 1e-6f) {
    const float offset = (next_val - prev_val) / denom;
    return std::clamp(offset, -0.5f, 0.5f);
  }
  const float diff = next_val - prev_val;
  if (diff > 0.0f) return 0.25f;
  if (diff < 0.0f) return -0.25f;
  return 0.0f;
}
}  // namespace

REGISTER_CALCULATOR(TensorsToHeatmapLandmarksCalculator);

absl::Status TensorsToHeatmapLandmarksCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
  cc->Outputs()
      .Tag(kNormLandmarksTag)
      .Set<mediapipe::NormalizedLandmarkList>();
  return absl::OkStatus();
}

absl::Status TensorsToHeatmapLandmarksCalculator::Open(
    mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  const auto& options =
      cc->Options<TensorsToHeatmapLandmarksCalculatorOptions>();
  if (options.has_num_keypoints()) num_keypoints_ = options.num_keypoints();
  if (options.has_use_udp()) use_udp_ = options.use_udp();
  if (options.has_subpixel_refinement()) {
    subpixel_refinement_ = options.subpixel_refinement();
  }

  ABSL_LOG(INFO) << "TensorsToHeatmapLandmarksCalculator::Open — "
                 << "num_keypoints=" << num_keypoints_
                 << " use_udp=" << use_udp_
                 << " subpixel_refinement=" << subpixel_refinement_;
  return absl::OkStatus();
}

absl::Status TensorsToHeatmapLandmarksCalculator::Process(
    mediapipe::CalculatorContext* cc) {
  if (cc->Inputs().Tag(kTensorsTag).IsEmpty()) {
    return absl::OkStatus();
  }

  const auto& tensors =
      cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();
  RET_CHECK(!tensors.empty()) << "TENSORS stream is empty.";

  const mediapipe::Tensor& hm_tensor = tensors[0];
  const auto& dims = hm_tensor.shape().dims;
  RET_CHECK_EQ(dims.size(), 4u)
      << "Heatmap tensor must be 4D [1, H, W, K], got " << dims.size() << "D";
  RET_CHECK_EQ(dims[0], 1) << "Batch size must be 1.";

  const int H = dims[1];
  const int W = dims[2];
  const int K = dims[3];
  RET_CHECK_GT(H, 1);
  RET_CHECK_GT(W, 1);
  RET_CHECK_GT(K, 0);

  if (K != num_keypoints_) {
    ABSL_LOG_FIRST_N(WARNING, 1)
        << "Heatmap tensor has K=" << K << " keypoints, options say "
        << num_keypoints_ << ". Proceeding with actual value.";
  }

  auto view = hm_tensor.GetCpuReadView();
  const float* data = view.buffer<float>();

  auto at = [&](int y, int x, int k) -> float {
    return data[(y * W + x) * K + k];
  };

  auto landmarks = std::make_unique<mediapipe::NormalizedLandmarkList>();
  const float norm_x_denom =
      use_udp_ ? static_cast<float>(W - 1) : static_cast<float>(W);
  const float norm_y_denom =
      use_udp_ ? static_cast<float>(H - 1) : static_cast<float>(H);

  for (int k = 0; k < K; ++k) {
    int best_x = 0;
    int best_y = 0;
    float best_val = at(0, 0, k);

    for (int y = 0; y < H; ++y) {
      const float* row = data + (y * W) * K + k;
      for (int x = 0; x < W; ++x) {
        const float v = row[x * K];
        if (v > best_val) {
          best_val = v;
          best_x = x;
          best_y = y;
        }
      }
    }

    float fx = static_cast<float>(best_x);
    float fy = static_cast<float>(best_y);

    if (subpixel_refinement_ && best_x > 0 && best_x < W - 1 && best_y > 0 &&
        best_y < H - 1) {
      fx += SubpixelOffset1D(at(best_y, best_x - 1, k), best_val,
                             at(best_y, best_x + 1, k));
      fy += SubpixelOffset1D(at(best_y - 1, best_x, k), best_val,
                             at(best_y + 1, best_x, k));
    }

    const float x_norm = use_udp_ ? (fx / norm_x_denom)
                                  : ((fx + 0.5f) / norm_x_denom);
    const float y_norm = use_udp_ ? (fy / norm_y_denom)
                                  : ((fy + 0.5f) / norm_y_denom);

    auto* lm = landmarks->add_landmark();
    lm->set_x(std::clamp(x_norm, 0.0f, 1.0f));
    lm->set_y(std::clamp(y_norm, 0.0f, 1.0f));
    lm->set_z(0.0f);
    lm->set_visibility(std::clamp(best_val, 0.0f, 1.0f));
  }

  cc->Outputs()
      .Tag(kNormLandmarksTag)
      .Add(landmarks.release(), cc->InputTimestamp());
  return absl::OkStatus();
}

absl::Status TensorsToHeatmapLandmarksCalculator::Close(
    mediapipe::CalculatorContext* cc) {
  ABSL_LOG(INFO) << "TensorsToHeatmapLandmarksCalculator::Close";
  return absl::OkStatus();
}

}  // namespace dsail
