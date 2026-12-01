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

#include "custom/calculators/pose_inference/tensors_to_simcc_landmarks_calculator.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/pose_inference/tensors_to_simcc_landmarks_calculator.pb.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

namespace {
constexpr char kTensorsTag[] = "TENSORS";
constexpr char kNormLandmarksTag[] = "NORM_LANDMARKS";

// Argmax + windowed softmax mass of a SimCC axis vector. `data` holds
// `length` logits. Returns the argmax bin index and sets *score to the
// softmax probability mass within ±`window_radius` bins of the argmax — a
// stable 0..1 confidence (a concentrated peak approaches 1, a flat
// distribution approaches (2*window_radius+1)/length).
// The first pass computes the argmax and the full softmax denominator using
// the online-softmax recurrence: on every new max the running sum is rescaled
// by exp(old_max - new_max), so no overflow and no second full pass. The
// window mass is then summed over the few window bins only.
int ArgmaxWithWindowMass(const float* data, int length, int window_radius,
                         float softmax_temperature, float* score) {
  int argmax = 0;
  float max_val = data[0];
  float sum_exp = 1.0f;  // exp((data[0] - max_val) * beta) == 1
  for (int i = 1; i < length; ++i) {
    const float v = data[i];
    if (v > max_val) {
      sum_exp =
          sum_exp * std::exp((max_val - v) * softmax_temperature) + 1.0f;
      max_val = v;
      argmax = i;
    } else {
      sum_exp += std::exp((v - max_val) * softmax_temperature);
    }
  }
  const int lo = std::max(0, argmax - window_radius);
  const int hi = std::min(length - 1, argmax + window_radius);
  float window_exp = 0.0f;
  for (int i = lo; i <= hi; ++i) {
    window_exp += std::exp((data[i] - max_val) * softmax_temperature);
  }
  *score = window_exp / sum_exp;
  return argmax;
}
}  // namespace

REGISTER_CALCULATOR(TensorsToSimCCLandmarksCalculator);

absl::Status TensorsToSimCCLandmarksCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
  cc->Outputs()
      .Tag(kNormLandmarksTag)
      .Set<mediapipe::NormalizedLandmarkList>();
  return absl::OkStatus();
}

absl::Status TensorsToSimCCLandmarksCalculator::Open(
    mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  const auto& options =
      cc->Options<TensorsToSimCCLandmarksCalculatorOptions>();
  if (options.has_num_keypoints()) num_keypoints_ = options.num_keypoints();
  if (options.has_simcc_split_ratio()) {
    simcc_split_ratio_ = options.simcc_split_ratio();
  }
  if (options.has_input_width()) input_width_ = options.input_width();
  if (options.has_input_height()) input_height_ = options.input_height();
  if (options.has_confidence_window_radius()) {
    window_radius_ = options.confidence_window_radius();
  }
  if (options.has_softmax_temperature()) {
    softmax_temperature_ = options.softmax_temperature();
  }
  RET_CHECK_GT(window_radius_, 0);
  RET_CHECK_GT(softmax_temperature_, 0.0f);

  ABSL_LOG(INFO) << "TensorsToSimCCLandmarksCalculator::Open — "
                 << "num_keypoints=" << num_keypoints_
                 << " simcc_split_ratio=" << simcc_split_ratio_
                 << " input_size=(" << input_width_ << "x" << input_height_
                 << ") confidence_window_radius=" << window_radius_
                 << " softmax_temperature=" << softmax_temperature_;
  return absl::OkStatus();
}

absl::Status TensorsToSimCCLandmarksCalculator::Process(
    mediapipe::CalculatorContext* cc) {
  if (cc->Inputs().Tag(kTensorsTag).IsEmpty()) {
    ABSL_DLOG(WARNING) << "TensorsToSimCCLandmarksCalculator: empty input.";
    return absl::OkStatus();
  }

  const auto& tensors =
      cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();
  RET_CHECK_EQ(tensors.size(), 2u)
      << "TENSORS must contain exactly 2 tensors (pred_x, pred_y), got "
      << tensors.size();

  const int expected_x_bins =
      static_cast<int>(input_width_ * simcc_split_ratio_);
  const int expected_y_bins =
      static_cast<int>(input_height_ * simcc_split_ratio_);

  // Identify which tensor is pred_x and which is pred_y by matching the last
  // (bins) dimension against the expected sizes from the options. If both
  // match equally (ambiguous), assume the model output order [pred_x, pred_y].
  int x_idx = 0;
  int y_idx = 1;
  const auto& dims0 = tensors[0].shape().dims;
  const auto& dims1 = tensors[1].shape().dims;
  RET_CHECK(!dims0.empty() && !dims1.empty()) << "Tensors must have dims.";
  const int bins0 = dims0.back();
  const int bins1 = dims1.back();
  if (bins0 == expected_y_bins && bins1 == expected_x_bins &&
      bins0 != expected_x_bins) {
    x_idx = 1;
    y_idx = 0;
  } else if (bins0 != expected_x_bins || bins1 != expected_y_bins) {
    ABSL_LOG(WARNING)
        << "Unexpected SimCC tensor bin dims: [" << bins0 << ", " << bins1
        << "] — expected [" << expected_x_bins << ", " << expected_y_bins
        << "]. Assuming output order [pred_x, pred_y].";
  }

  const mediapipe::Tensor& x_tensor = tensors[x_idx];
  const mediapipe::Tensor& y_tensor = tensors[y_idx];
  const auto& x_dims = x_tensor.shape().dims;
  const auto& y_dims = y_tensor.shape().dims;

  // Accept [K, bins] or [1, K, bins]; batch size must be 1 (one person crop).
  const int x_rank = x_dims.size();
  const int y_rank = y_dims.size();
  RET_CHECK(x_rank == 2 || x_rank == 3)
      << "pred_x must be 2D or 3D, got " << x_rank << "D";
  RET_CHECK(y_rank == 2 || y_rank == 3)
      << "pred_y must be 2D or 3D, got " << y_rank << "D";
  if (x_rank == 3) RET_CHECK_EQ(x_dims[0], 1) << "Batch size must be 1.";
  if (y_rank == 3) RET_CHECK_EQ(y_dims[0], 1) << "Batch size must be 1.";

  const int K = x_dims[x_rank - 2];
  const int x_bins = x_dims[x_rank - 1];
  RET_CHECK_EQ(y_dims[y_rank - 2], K)
      << "pred_x and pred_y disagree on keypoint count.";
  const int y_bins = y_dims[y_rank - 1];

  if (K != num_keypoints_) {
    ABSL_LOG(WARNING) << "SimCC tensors have K=" << K << " keypoints, options "
                      << "say num_keypoints=" << num_keypoints_
                      << ". Proceeding with actual value.";
  }

  auto x_view = x_tensor.GetCpuReadView();
  auto y_view = y_tensor.GetCpuReadView();
  const float* x_data = x_view.buffer<float>();
  const float* y_data = y_view.buffer<float>();

  auto landmarks = std::make_unique<mediapipe::NormalizedLandmarkList>();
  float score_sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    float conf_x, conf_y;
    const int x_argmax = ArgmaxWithWindowMass(
        x_data + k * x_bins, x_bins, window_radius_, softmax_temperature_,
        &conf_x);
    const int y_argmax = ArgmaxWithWindowMass(
        y_data + k * y_bins, y_bins, window_radius_, softmax_temperature_,
        &conf_y);

    const float x_px = x_argmax / simcc_split_ratio_;
    const float y_px = y_argmax / simcc_split_ratio_;

    auto* lm = landmarks->add_landmark();
    lm->set_x(x_px / input_width_);
    lm->set_y(y_px / input_height_);
    lm->set_z(0.0f);
    // Per-keypoint visibility: the weaker of the two axis confidences. The
    // windowed softmax mass is stable in 0..1, so downstream thresholds in
    // the 0.3-0.5 range are meaningful.
    const float score = std::min(conf_x, conf_y);
    lm->set_visibility(score);
    score_sum += score;
  }

  const float avg_score = K > 0 ? score_sum / K : 0.0f;
  // Always emit: weak frames carry low visibility scores instead of no
  // packet, keeping the downstream smoothing streams continuous. The
  // tracking-lost decision (after ~max_hold_frames consecutive weak frames)
  // is owned by LandmarksHoldCalculator downstream.
  ABSL_DLOG(INFO) << "TensorsToSimCCLandmarksCalculator: avg score "
                  << avg_score << ".";

  cc->Outputs()
      .Tag(kNormLandmarksTag)
      .Add(landmarks.release(), cc->InputTimestamp());
  return absl::OkStatus();
}

absl::Status TensorsToSimCCLandmarksCalculator::Close(
    mediapipe::CalculatorContext* cc) {
  ABSL_LOG(INFO) << "TensorsToSimCCLandmarksCalculator::Close";
  return absl::OkStatus();
}

}  // namespace dsail
