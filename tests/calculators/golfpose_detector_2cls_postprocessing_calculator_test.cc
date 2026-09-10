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
// Unit tests for GolfPoseDetector2clsPostprocessingCalculator.

#include <algorithm>
#include <memory>
#include <vector>

#include "custom/calculators/golfpose/letterbox_padding_info.h"
#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

constexpr int kNumAnchors = 8400;
constexpr int kNumClasses = 2;

// Helper: build a CalculatorRunner for the 2cls postprocessor.
mediapipe::CalculatorRunner MakeRunner() {
  return mediapipe::CalculatorRunner(R"(
    calculator: "GolfPoseDetector2clsPostprocessingCalculator"
    input_stream: "TENSORS:tensors"
    input_stream: "PAD_INFO:pad_info"
    output_stream: "PERSON_DETECTIONS:person_detections"
    output_stream: "CLUB_DETECTIONS:club_detections"
    output_stream: "PERSON_NORM_RECTS:person_rects"
    output_stream: "CLUB_NORM_RECTS:club_rects"
  )");
}

// Helper: allocate zeroed boxes [1, N, 4] and scores [1, N, 2].
std::unique_ptr<std::vector<mediapipe::Tensor>> MakeZeroTensors() {
  auto tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
  tensors->emplace_back(mediapipe::Tensor::ElementType::kFloat32,
                        mediapipe::Tensor::Shape({1, kNumAnchors, 4}));
  tensors->emplace_back(mediapipe::Tensor::ElementType::kFloat32,
                        mediapipe::Tensor::Shape({1, kNumAnchors, kNumClasses}));
  {
    auto bv = (*tensors)[0].GetCpuWriteView();
    std::fill(bv.buffer<float>(), bv.buffer<float>() + kNumAnchors * 4, 0.0f);
  }
  {
    auto sv = (*tensors)[1].GetCpuWriteView();
    std::fill(sv.buffer<float>(),
              sv.buffer<float>() + kNumAnchors * kNumClasses, 0.0f);
  }
  return tensors;
}

// Helper: build a trivial (no-pad, 1:1 scale) LetterboxPaddingInfo.
LetterboxPaddingInfo MakeTrivialPadInfo(int w = 640, int h = 640) {
  LetterboxPaddingInfo pad;
  pad.orig_width   = w;
  pad.orig_height  = h;
  pad.target_width  = 640;
  pad.target_height = 640;
  pad.scale = static_cast<float>(640) / std::max(w, h);
  pad.pad_x = (640 - w * pad.scale) / 2.0f;
  pad.pad_y = (640 - h * pad.scale) / 2.0f;
  return pad;
}

// ── Tests ────────────────────────────────────────────────────────────────────

TEST(GolfPoseDetector2clsPostprocessingTest, EmptyTensorsProduceNoDetections) {
  auto runner = MakeRunner();

  auto tensors = MakeZeroTensors();
  auto pad_info = MakeTrivialPadInfo();

  runner.MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(tensors.release())
          .At(mediapipe::Timestamp(0)));
  runner.MutableInputs()->Tag("PAD_INFO").packets.push_back(
      mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info)
          .At(mediapipe::Timestamp(0)));

  MP_ASSERT_OK(runner.Run());

  const auto& person_out =
      runner.Outputs().Tag("PERSON_DETECTIONS").packets;
  const auto& club_out =
      runner.Outputs().Tag("CLUB_DETECTIONS").packets;

  ASSERT_EQ(person_out.size(), 1);
  ASSERT_EQ(club_out.size(), 1);
  EXPECT_EQ(
      person_out[0].Get<std::vector<mediapipe::Detection>>().size(), 0);
  EXPECT_EQ(
      club_out[0].Get<std::vector<mediapipe::Detection>>().size(), 0);
}

TEST(GolfPoseDetector2clsPostprocessingTest, PersonAndClubDetectedSeparately) {
  auto runner = MakeRunner();
  auto tensors = MakeZeroTensors();
  auto pad_info = MakeTrivialPadInfo(640, 640);

  {
    auto bv = (*tensors)[0].GetCpuWriteView();
    auto sv = (*tensors)[1].GetCpuWriteView();
    float* b = bv.buffer<float>();
    float* s = sv.buffer<float>();

    // Anchor 0: strong person detection [0.1, 0.1, 0.5, 0.7]
    b[0] = 0.1f; b[1] = 0.1f; b[2] = 0.5f; b[3] = 0.7f;
    s[0 * kNumClasses + 0] = 0.92f;  // person score
    s[0 * kNumClasses + 1] = 0.0001f;  // club score (below 0.001 threshold)

    // Anchor 1: strong club detection [0.6, 0.2, 0.8, 0.9]
    b[4] = 0.6f; b[5] = 0.2f; b[6] = 0.8f; b[7] = 0.9f;
    s[1 * kNumClasses + 0] = 0.0001f;  // person score (below 0.001 threshold)
    s[1 * kNumClasses + 1] = 0.88f;  // club score
  }

  runner.MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(tensors.release())
          .At(mediapipe::Timestamp(0)));
  runner.MutableInputs()->Tag("PAD_INFO").packets.push_back(
      mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info)
          .At(mediapipe::Timestamp(0)));

  MP_ASSERT_OK(runner.Run());

  const auto& person_dets =
      runner.Outputs().Tag("PERSON_DETECTIONS").packets[0]
          .Get<std::vector<mediapipe::Detection>>();
  const auto& club_dets =
      runner.Outputs().Tag("CLUB_DETECTIONS").packets[0]
          .Get<std::vector<mediapipe::Detection>>();

  ASSERT_EQ(person_dets.size(), 1);
  ASSERT_EQ(club_dets.size(), 1);

  EXPECT_EQ(person_dets[0].label(0), "golfer");
  EXPECT_NEAR(person_dets[0].score(0), 0.92f, 1e-4f);

  EXPECT_EQ(club_dets[0].label(0), "club");
  EXPECT_NEAR(club_dets[0].score(0), 0.88f, 1e-4f);
}

TEST(GolfPoseDetector2clsPostprocessingTest, NMSSuppressesDuplicates) {
  auto runner = MakeRunner();
  auto tensors = MakeZeroTensors();
  auto pad_info = MakeTrivialPadInfo(640, 640);

  {
    auto bv = (*tensors)[0].GetCpuWriteView();
    auto sv = (*tensors)[1].GetCpuWriteView();
    float* b = bv.buffer<float>();
    float* s = sv.buffer<float>();

    // Two nearly identical person boxes — second should be suppressed
    b[0] = 0.1f; b[1] = 0.1f; b[2] = 0.6f; b[3] = 0.8f;
    s[0 * kNumClasses + 0] = 0.95f;

    b[4] = 0.11f; b[5] = 0.11f; b[6] = 0.61f; b[7] = 0.81f;
    s[1 * kNumClasses + 0] = 0.90f;

    // A clearly separate person box (should survive NMS)
    b[8] = 0.65f; b[9] = 0.05f; b[10] = 0.95f; b[11] = 0.50f;
    s[2 * kNumClasses + 0] = 0.80f;
  }

  runner.MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(tensors.release())
          .At(mediapipe::Timestamp(0)));
  runner.MutableInputs()->Tag("PAD_INFO").packets.push_back(
      mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info)
          .At(mediapipe::Timestamp(0)));

  MP_ASSERT_OK(runner.Run());

  const auto& person_dets =
      runner.Outputs().Tag("PERSON_DETECTIONS").packets[0]
          .Get<std::vector<mediapipe::Detection>>();

  // Expect 2 survivors: best of the duplicates + the separate box
  EXPECT_EQ(person_dets.size(), 2);
  EXPECT_NEAR(person_dets[0].score(0), 0.95f, 1e-4f);
}

TEST(GolfPoseDetector2clsPostprocessingTest, NormRectsMatchDetections) {
  auto runner = MakeRunner();
  auto tensors = MakeZeroTensors();
  auto pad_info = MakeTrivialPadInfo(640, 640);

  {
    auto bv = (*tensors)[0].GetCpuWriteView();
    auto sv = (*tensors)[1].GetCpuWriteView();
    float* b = bv.buffer<float>();
    float* s = sv.buffer<float>();

    b[0] = 0.1f; b[1] = 0.2f; b[2] = 0.5f; b[3] = 0.7f;
    s[0 * kNumClasses + 0] = 0.90f;
  }

  runner.MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(tensors.release())
          .At(mediapipe::Timestamp(0)));
  runner.MutableInputs()->Tag("PAD_INFO").packets.push_back(
      mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info)
          .At(mediapipe::Timestamp(0)));

  MP_ASSERT_OK(runner.Run());

  const auto& person_rects =
      runner.Outputs().Tag("PERSON_NORM_RECTS").packets[0]
          .Get<std::vector<mediapipe::NormalizedRect>>();

  ASSERT_EQ(person_rects.size(), 1);
  // center_x should be midpoint of [0.1, 0.5] = 0.3
  EXPECT_NEAR(person_rects[0].x_center(), 0.3f, 0.01f);
  // width should be 0.5 - 0.1 = 0.4
  EXPECT_NEAR(person_rects[0].width(), 0.4f, 0.01f);
}

}  // namespace
}  // namespace dsail
