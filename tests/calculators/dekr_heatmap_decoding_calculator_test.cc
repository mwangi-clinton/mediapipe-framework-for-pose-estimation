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

// Unit tests for DekrHeatmapDecodingCalculator.
//
// Tests verify:
//   1. PersonModel  — [1, 17, 160, 160] heatmap; clear single peak per joint.
//   2. ClubModel    — [1,  5, 160, 160] heatmap; fewer joints, same decoder.
//   3. ArgmaxPrecision — peak placed at a known (h, w); decoded (x, y) matches.
//   4. ConfidenceThreshold — joints below 0.1 are suppressed (visibility=0).
//   5. SubpixelRefinement — symmetric neighbours → refined peak equals argmax.
//   6. AllJointsLow — all values zero → all joints suppressed.
//   7. EmptyTensors — empty packet is forwarded without crash.
//   8. PeakAtCorner — peak at top-left corner decodes cleanly.
//   9. PeakAtEdge   — peak at bottom-right corner decodes cleanly.

#include "custom/calculators/golfpose/dekr_heatmap_decoding_calculator.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

// ─── helpers ────────────────────────────────────────────────────────────────

// Graph text shared by every test — only TENSORS in, POSE_LANDMARKS out.
constexpr char kGraphConfig[] = R"(
  calculator: "DekrHeatmapDecodingCalculator"
  input_stream: "TENSORS:tensors"
  output_stream: "POSE_LANDMARKS:pose_landmarks"
)";

// Build a [1, K, Hm, Wm] NCHW tensor filled with `fill_val`.
// Optionally place a spike of `peak_val` at joint [k_peak] at position
// (peak_h, peak_w).
mediapipe::Tensor MakeHeatmapTensor(
    int K, int Hm, int Wm,
    float fill_val = 0.0f,
    int k_peak = -1, int peak_h = -1, int peak_w = -1,
    float peak_val = 0.95f) {
  mediapipe::Tensor t(mediapipe::Tensor::ElementType::kFloat32,
                      mediapipe::Tensor::Shape({1, K, Hm, Wm}));
  {
    auto view = t.GetCpuWriteView();
    float* d = view.buffer<float>();
    std::fill(d, d + K * Hm * Wm, fill_val);
    if (k_peak >= 0 && peak_h >= 0 && peak_w >= 0) {
      // NCHW index: n=0, c=k_peak, h=peak_h, w=peak_w
      d[k_peak * Hm * Wm + peak_h * Wm + peak_w] = peak_val;
    }
  }
  return t;
}

// Feed one tensor packet into a fresh runner and return the output packet list.
const std::vector<mediapipe::Packet>& RunCalculator(
    mediapipe::CalculatorRunner& runner,
    mediapipe::Tensor tensor,
    mediapipe::Timestamp ts = mediapipe::Timestamp(1)) {
  auto tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
  tensors->push_back(std::move(tensor));
  runner.MutableInputs()
      ->Tag("TENSORS")
      .packets.push_back(
          mediapipe::Adopt(tensors.release()).At(ts));
  MP_EXPECT_OK(runner.Run());
  return runner.Outputs().Tag("POSE_LANDMARKS").packets;
}

// ─── Test 1: person model — 17 joints, 160×160 ─────────────────────────────

TEST(DekrHeatmapDecodingCalculatorTest, PersonModel17Keypoints) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 17, Hm = 160, Wm = 160;
  // Place joint 0 peak at (80, 80) with high confidence.
  auto tensor = MakeHeatmapTensor(K, Hm, Wm, /*fill=*/0.0f,
                                  /*k_peak=*/0, /*h=*/80, /*w=*/80,
                                  /*peak_val=*/0.9f);

  const auto& packets = RunCalculator(runner, std::move(tensor));
  ASSERT_EQ(packets.size(), 1u);

  const auto& lm_vec =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>();
  ASSERT_EQ(lm_vec.size(), 1u);

  const auto& lm_list = lm_vec[0];
  EXPECT_EQ(lm_list.landmark_size(), K);

  // Joint 0 should be visible with high confidence.
  EXPECT_GT(lm_list.landmark(0).visibility(), 0.5f);
  EXPECT_GT(lm_list.landmark(0).x(), 0.0f);
  EXPECT_GT(lm_list.landmark(0).y(), 0.0f);

  // All other joints have fill_val=0 < threshold → suppressed.
  for (int k = 1; k < K; ++k) {
    EXPECT_FLOAT_EQ(lm_list.landmark(k).visibility(), 0.0f)
        << "Joint " << k << " should be suppressed";
  }
}

// ─── Test 2: club model — 5 joints, 160×160 ────────────────────────────────

TEST(DekrHeatmapDecodingCalculatorTest, ClubModel5Keypoints) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 5, Hm = 160, Wm = 160;
  auto tensor = MakeHeatmapTensor(K, Hm, Wm, 0.0f,
                                  /*k_peak=*/2, /*h=*/40, /*w=*/120,
                                  0.88f);

  const auto& packets = RunCalculator(runner, std::move(tensor));
  ASSERT_EQ(packets.size(), 1u);

  const auto& lm_list =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0];
  EXPECT_EQ(lm_list.landmark_size(), K);

  // Joint 2 is the only visible one.
  EXPECT_GT(lm_list.landmark(2).visibility(), 0.5f);
  for (int k = 0; k < K; ++k) {
    if (k == 2) continue;
    EXPECT_FLOAT_EQ(lm_list.landmark(k).visibility(), 0.0f)
        << "Joint " << k << " should be suppressed";
  }
}

// ─── Test 3: argmax → normalised coordinate accuracy ───────────────────────
// Peak at (peak_h, peak_w) in [Hm, Wm] grid should produce
//   x ≈ (peak_w + 0.5) / Wm
//   y ≈ (peak_h + 0.5) / Hm
// (exact when all neighbours are zero so sub-pixel refinement has no effect).

TEST(DekrHeatmapDecodingCalculatorTest, ArgmaxCoordinatePrecision) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 1, Hm = 160, Wm = 160;
  const int peak_h = 32, peak_w = 96;

  auto tensor = MakeHeatmapTensor(K, Hm, Wm, 0.0f,
                                  0, peak_h, peak_w, 0.95f);

  const auto& packets = RunCalculator(runner, std::move(tensor));
  const auto& lm = packets[0]
      .Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0]
      .landmark(0);

  // Sub-pixel refinement: with zero neighbours the centroid collapses to the
  // argmax position, so we expect the exact formula result.
  const float expected_x = (peak_w + 0.5f) / static_cast<float>(Wm);
  const float expected_y = (peak_h + 0.5f) / static_cast<float>(Hm);

  EXPECT_NEAR(lm.x(), expected_x, 2e-3f);
  EXPECT_NEAR(lm.y(), expected_y, 2e-3f);
  EXPECT_NEAR(lm.visibility(), 0.95f, 1e-3f);
}

// ─── Test 4: confidence threshold suppression ───────────────────────────────
// Default score_threshold = 0.1. Joints below this must be emitted as (0,0,0).

TEST(DekrHeatmapDecodingCalculatorTest, ConfidenceThresholdSuppression) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 3, Hm = 160, Wm = 160;
  mediapipe::Tensor t(mediapipe::Tensor::ElementType::kFloat32,
                      mediapipe::Tensor::Shape({1, K, Hm, Wm}));
  {
    auto view = t.GetCpuWriteView();
    float* d = view.buffer<float>();
    std::fill(d, d + K * Hm * Wm, 0.0f);
    // Joint 0: above threshold
    d[0 * Hm * Wm + 10 * Wm + 10] = 0.5f;
    // Joint 1: exactly at threshold — should be visible (>= 0.1)
    d[1 * Hm * Wm + 20 * Wm + 20] = 0.1f;
    // Joint 2: below threshold
    d[2 * Hm * Wm + 30 * Wm + 30] = 0.05f;
  }

  const auto& packets = RunCalculator(runner, std::move(t));
  const auto& lm_list =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0];

  EXPECT_GT(lm_list.landmark(0).visibility(), 0.0f) << "joint 0 above threshold";
  EXPECT_GT(lm_list.landmark(1).visibility(), 0.0f) << "joint 1 at threshold";
  EXPECT_FLOAT_EQ(lm_list.landmark(2).visibility(), 0.0f) << "joint 2 suppressed";
  EXPECT_FLOAT_EQ(lm_list.landmark(2).x(), 0.0f);
  EXPECT_FLOAT_EQ(lm_list.landmark(2).y(), 0.0f);
}

// ─── Test 5: sub-pixel refinement — symmetric neighbours ───────────────────
// When the 3×3 neighbourhood around the peak is symmetric (equal values at
// all offsets), the weighted centroid should equal the argmax exactly.

TEST(DekrHeatmapDecodingCalculatorTest, SubpixelSymmetricNeighbours) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 1, Hm = 160, Wm = 160;
  const int ph = 80, pw = 80;

  mediapipe::Tensor t(mediapipe::Tensor::ElementType::kFloat32,
                      mediapipe::Tensor::Shape({1, K, Hm, Wm}));
  {
    auto view = t.GetCpuWriteView();
    float* d = view.buffer<float>();
    std::fill(d, d + Hm * Wm, 0.0f);
    // Peak
    d[ph * Wm + pw] = 1.0f;
    // Symmetric neighbours (equal in all 4 directions → centroid = peak)
    float side = 0.5f;
    d[(ph - 1) * Wm + pw] = side;
    d[(ph + 1) * Wm + pw] = side;
    d[ph * Wm + (pw - 1)] = side;
    d[ph * Wm + (pw + 1)] = side;
  }

  const auto& packets = RunCalculator(runner, std::move(t));
  const auto& lm =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0]
      .landmark(0);

  const float expected_x = (pw + 0.5f) / Wm;
  const float expected_y = (ph + 0.5f) / Hm;
  EXPECT_NEAR(lm.x(), expected_x, 1e-3f);
  EXPECT_NEAR(lm.y(), expected_y, 1e-3f);
}

// ─── Test 6: all joints low — all suppressed ────────────────────────────────

TEST(DekrHeatmapDecodingCalculatorTest, AllJointsLowAllSuppressed) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 17, Hm = 160, Wm = 160;
  // fill_val = 0.0 → all peaks will be 0.0 < 0.1 threshold
  auto tensor = MakeHeatmapTensor(K, Hm, Wm, 0.0f);

  const auto& packets = RunCalculator(runner, std::move(tensor));
  const auto& lm_list =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0];
  ASSERT_EQ(lm_list.landmark_size(), K);

  for (int k = 0; k < K; ++k) {
    EXPECT_FLOAT_EQ(lm_list.landmark(k).visibility(), 0.0f)
        << "joint " << k << " should be suppressed";
    EXPECT_FLOAT_EQ(lm_list.landmark(k).x(), 0.0f);
    EXPECT_FLOAT_EQ(lm_list.landmark(k).y(), 0.0f);
  }
}

// ─── Test 7: empty TENSORS packet forwarded without crash ───────────────────

TEST(DekrHeatmapDecodingCalculatorTest, EmptyTensorPacketNocrash) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  // Send an empty packet on TENSORS — calculator should return OkStatus.
  runner.MutableInputs()
      ->Tag("TENSORS")
      .packets.push_back(mediapipe::Packet().At(mediapipe::Timestamp(1)));

  MP_EXPECT_OK(runner.Run());

  // No output packet should be emitted.
  EXPECT_TRUE(
      runner.Outputs().Tag("POSE_LANDMARKS").packets.empty());
}

// ─── Test 8: peak at top-left corner (0, 0) ────────────────────────────────

TEST(DekrHeatmapDecodingCalculatorTest, PeakAtTopLeftCorner) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 1, Hm = 160, Wm = 160;
  auto tensor = MakeHeatmapTensor(K, Hm, Wm, 0.0f, 0, 0, 0, 0.9f);

  const auto& packets = RunCalculator(runner, std::move(tensor));
  const auto& lm =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0]
      .landmark(0);

  // The sub-pixel window at the corner is clamped; the result should still be
  // near (0, 0) in normalised space.
  EXPECT_GE(lm.x(), 0.0f);
  EXPECT_GE(lm.y(), 0.0f);
  EXPECT_LT(lm.x(), 0.05f);  // within 5% of the left edge
  EXPECT_LT(lm.y(), 0.05f);
  EXPECT_GT(lm.visibility(), 0.5f);
}

// ─── Test 9: peak at bottom-right corner (Hm-1, Wm-1) ─────────────────────

TEST(DekrHeatmapDecodingCalculatorTest, PeakAtBottomRightCorner) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 1, Hm = 160, Wm = 160;
  auto tensor = MakeHeatmapTensor(K, Hm, Wm, 0.0f,
                                  0, Hm - 1, Wm - 1, 0.9f);

  const auto& packets = RunCalculator(runner, std::move(tensor));
  const auto& lm =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0]
      .landmark(0);

  EXPECT_GT(lm.x(), 0.95f);  // within 5% of the right edge
  EXPECT_GT(lm.y(), 0.95f);
  EXPECT_LE(lm.x(), 1.0f);
  EXPECT_LE(lm.y(), 1.0f);
  EXPECT_GT(lm.visibility(), 0.5f);
}

// ─── Test 10: multiple joints, each at a unique grid position ───────────────
// Verifies that the argmax is computed independently per channel and that
// the order of decoded landmarks matches the joint (channel) index.

TEST(DekrHeatmapDecodingCalculatorTest, MultipleJointsIndependentArgmax) {
  mediapipe::CalculatorRunner runner(kGraphConfig);

  const int K = 5, Hm = 160, Wm = 160;

  // Precomputed expected peak positions for each joint.
  const int peaks_h[5] = {10, 40, 80, 120, 150};
  const int peaks_w[5] = {20, 60, 80, 100, 140};

  mediapipe::Tensor t(mediapipe::Tensor::ElementType::kFloat32,
                      mediapipe::Tensor::Shape({1, K, Hm, Wm}));
  {
    auto view = t.GetCpuWriteView();
    float* d = view.buffer<float>();
    std::fill(d, d + K * Hm * Wm, 0.0f);
    for (int k = 0; k < K; ++k) {
      d[k * Hm * Wm + peaks_h[k] * Wm + peaks_w[k]] = 0.8f + 0.02f * k;
    }
  }

  const auto& packets = RunCalculator(runner, std::move(t));
  const auto& lm_list =
      packets[0].Get<std::vector<mediapipe::NormalizedLandmarkList>>()[0];
  ASSERT_EQ(lm_list.landmark_size(), K);

  for (int k = 0; k < K; ++k) {
    const float exp_x = (peaks_w[k] + 0.5f) / Wm;
    const float exp_y = (peaks_h[k] + 0.5f) / Hm;
    EXPECT_NEAR(lm_list.landmark(k).x(), exp_x, 2e-3f) << "joint " << k;
    EXPECT_NEAR(lm_list.landmark(k).y(), exp_y, 2e-3f) << "joint " << k;
    EXPECT_GT(lm_list.landmark(k).visibility(), 0.5f) << "joint " << k;
  }
}

}  // namespace
}  // namespace dsail
