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

#include "custom/calculators/golfpose/dekr_heatmap_decoding_calculator.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

namespace {

constexpr char kTensorsTag[]        = "TENSORS";
constexpr char kPoseLandmarksTag[]  = "POSE_LANDMARKS";

// ─── Inline helpers ──────────────────────────────────────────────────────────

// Index into a NCHW float buffer: [n, c, h, w]
inline int NchwIdx(int n, int c, int h, int w, int C, int H, int W) {
  return ((n * C + c) * H + h) * W + w;
}

// Clamp an integer to [lo, hi].
inline int Clamp(int v, int lo, int hi) {
  return std::max(lo, std::min(hi, v));
}

// ─── Sub-pixel refinement ────────────────────────────────────────────────────
//
// Given the argmax location (peak_h, peak_w) in a single-joint heatmap of
// size Hm × Wm, refine to sub-pixel precision using the weighted centroid of
// a (kernel × kernel) neighbourhood (default 3 × 3).
//
// This mirrors the "shift_heatmap" logic used in the original DEKR inference
// code and is cheap to compute.
//
// Returns the refined (col_f, row_f) position in [0, Wm) × [0, Hm).
std::pair<float, float> RefineSubpixel(
    const float* slice,
    int peak_h, int peak_w,
    int Hm, int Wm,
    int stride_h, int stride_w,
    int kernel) {
  const int half = kernel / 2;
  float sum_w = 0.f, sum_x = 0.f, sum_y = 0.f;

  for (int dh = -half; dh <= half; ++dh) {
    for (int dw = -half; dw <= half; ++dw) {
      int rh = Clamp(peak_h + dh, 0, Hm - 1);
      int rw = Clamp(peak_w + dw, 0, Wm - 1);
      float v = slice[rh * stride_h + rw * stride_w];
      if (v < 0.f) v = 0.f;  // treat negative scores as zero weight
      sum_w += v;
      sum_x += v * static_cast<float>(peak_w + dw);
      sum_y += v * static_cast<float>(peak_h + dh);
    }
  }

  if (sum_w < 1e-6f) {
    return {static_cast<float>(peak_w), static_cast<float>(peak_h)};
  }
  return {sum_x / sum_w, sum_y / sum_w};
}

// ─── Per-joint argmax + refinement ───────────────────────────────────────────
//
// For joint k in heatmap data (supports both NHWC and NCHW layouts), find
// the peak and return:
//   out_x, out_y   normalised coordinates in [0, 1] (image space)
//   out_score      raw peak confidence value
void DecodeJoint(const float* hm_data,
                 int k, int K, int Hm, int Wm,
                 int stride_k, int stride_h, int stride_w,
                 int kernel,
                 float& out_x, float& out_y, float& out_score) {
  const float* slice = hm_data + k * stride_k;

  // Argmax over the Hm×Wm grid.
  int peak_h = 0, peak_w = 0;
  float peak_val = slice[0];
  for (int h = 0; h < Hm; ++h) {
    for (int w = 0; w < Wm; ++w) {
      float v = slice[h * stride_h + w * stride_w];
      if (v > peak_val) {
        peak_val = v;
        peak_h = h;
        peak_w = w;
      }
    }
  }
  out_score = peak_val;

  // Sub-pixel refinement.
  auto [ref_x, ref_y] = RefineSubpixel(slice, peak_h, peak_w, Hm, Wm,
                                       stride_h, stride_w, kernel);

  // Map grid position to normalised image coordinates [0, 1].
  out_x = (ref_x + 0.5f) / static_cast<float>(Wm);
  out_y = (ref_y + 0.5f) / static_cast<float>(Hm);
}

}  // namespace

// ─── GetContract ─────────────────────────────────────────────────────────────

absl::Status DekrHeatmapDecodingCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
  if (cc->Outputs().HasTag("NORM_LANDMARKS")) {
    cc->Outputs()
        .Tag("NORM_LANDMARKS")
        .Set<std::vector<mediapipe::NormalizedLandmarkList>>();
  }
  if (cc->Outputs().HasTag(kPoseLandmarksTag)) {
    cc->Outputs()
        .Tag(kPoseLandmarksTag)
        .Set<std::vector<mediapipe::NormalizedLandmarkList>>();
  }
  return absl::OkStatus();
}

// ─── Open ────────────────────────────────────────────────────────────────────

absl::Status DekrHeatmapDecodingCalculator::Open(
    mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));
  ABSL_LOG(INFO) << "DekrHeatmapDecodingCalculator::Open"
                 << " score_threshold=" << score_threshold_
                 << " gaussian_kernel=" << gaussian_kernel_;
  return absl::OkStatus();
}

// ─── Process ─────────────────────────────────────────────────────────────────

absl::Status DekrHeatmapDecodingCalculator::Process(
    mediapipe::CalculatorContext* cc) {
  if (cc->Inputs().Tag(kTensorsTag).IsEmpty()) {
    return absl::OkStatus();
  }

  const auto& tensors =
      cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();

  // The DEKR model outputs heatmap tensors.
  RET_CHECK_GE(tensors.size(), 1u)
      << "DekrHeatmapDecodingCalculator: expected at least 1 tensor "
         "(heatmaps), got " << tensors.size();

  const mediapipe::Tensor& hm_tensor = tensors[0];
  const auto& dims = hm_tensor.shape().dims;

  RET_CHECK_EQ(dims.size(), 4u)
      << "Heatmap tensor must be 4D, got " << dims.size();

  const int N  = dims[0];
  RET_CHECK_EQ(N, 1) << "DekrHeatmapDecodingCalculator: batch size must be 1";

  // Auto-detect layout: NHWC [1, Hm, Wm, K] vs NCHW [1, K, Hm, Wm]
  int K = 0, Hm = 0, Wm = 0;
  int stride_k = 0, stride_h = 0, stride_w = 0;
  if (dims[3] <= dims[1] && dims[3] <= dims[2]) {
    // NHWC layout (standard TFLite): [1, Hm, Wm, K]
    Hm = dims[1];
    Wm = dims[2];
    K  = dims[3];
    stride_h = Wm * K;
    stride_w = K;
    stride_k = 1;
  } else {
    // NCHW layout (PyTorch native): [1, K, Hm, Wm]
    K  = dims[1];
    Hm = dims[2];
    Wm = dims[3];
    stride_k = Hm * Wm;
    stride_h = Wm;
    stride_w = 1;
  }

  RET_CHECK_GT(K,  0) << "Number of keypoints must be > 0";
  RET_CHECK_GT(Hm, 0) << "Heatmap height must be > 0";
  RET_CHECK_GT(Wm, 0) << "Heatmap width must be > 0";

  ABSL_DLOG(INFO) << "DEKR heatmap: K=" << K << " Hm=" << Hm << " Wm=" << Wm;

  auto cpu_view = hm_tensor.GetCpuReadView();
  const float* hm_data = cpu_view.buffer<float>();

  // Build a single NormalizedLandmarkList (one instance — argmax decoder).
  mediapipe::NormalizedLandmarkList lm_list;
  lm_list.mutable_landmark()->Reserve(K);

  for (int k = 0; k < K; ++k) {
    float x, y, score;
    DecodeJoint(hm_data, k, K, Hm, Wm, stride_k, stride_h, stride_w,
                gaussian_kernel_, x, y, score);

    auto* lm = lm_list.add_landmark();
    if (score >= score_threshold_) {
      lm->set_x(x);
      lm->set_y(y);
      lm->set_z(0.0f);
      lm->set_visibility(score);
    } else {
      // Joint not detected — emit at origin with zero visibility.
      lm->set_x(0.0f);
      lm->set_y(0.0f);
      lm->set_z(0.0f);
      lm->set_visibility(0.0f);
    }
  }

  auto result = std::make_unique<std::vector<mediapipe::NormalizedLandmarkList>>();
  result->push_back(std::move(lm_list));

  if (cc->Outputs().HasTag("NORM_LANDMARKS")) {
    cc->Outputs()
        .Tag("NORM_LANDMARKS")
        .Add(result.release(), cc->InputTimestamp());
  } else if (cc->Outputs().HasTag(kPoseLandmarksTag)) {
    cc->Outputs()
        .Tag(kPoseLandmarksTag)
        .Add(result.release(), cc->InputTimestamp());
  }

  return absl::OkStatus();
}

// ─── Close ───────────────────────────────────────────────────────────────────

absl::Status DekrHeatmapDecodingCalculator::Close(
    mediapipe::CalculatorContext* cc) {
  ABSL_LOG(INFO) << "DekrHeatmapDecodingCalculator::Close";
  return absl::OkStatus();
}

REGISTER_CALCULATOR(DekrHeatmapDecodingCalculator);

}  // namespace dsail
