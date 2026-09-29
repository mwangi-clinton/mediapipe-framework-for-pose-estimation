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

#include "custom/calculators/pose/landmarks_hold_calculator.h"

#include <memory>
#include <string>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

mediapipe::CalculatorRunner MakeRunner(const std::string& options = "") {
  return mediapipe::CalculatorRunner(
      R"(
    calculator: "LandmarksHoldCalculator"
    input_stream: "NORM_LANDMARKS:landmarks"
    input_stream: "TICK:tick"
    output_stream: "NORM_LANDMARKS:held_landmarks"
    options: {
      [dsail.LandmarksHoldCalculatorOptions.ext] {
      )" +
      options + R"(
      }
    }
  )");
}

std::unique_ptr<mediapipe::NormalizedLandmarkList> MakeLandmarks(
    float visibility) {
  auto landmarks = std::make_unique<mediapipe::NormalizedLandmarkList>();
  for (int i = 0; i < 17; ++i) {
    auto* lm = landmarks->add_landmark();
    lm->set_x(0.01f * i);
    lm->set_y(0.02f * i);
    lm->set_visibility(visibility);
  }
  return landmarks;
}

void PushTick(mediapipe::CalculatorRunner* runner, int64_t timestamp) {
  auto tick = std::make_unique<int>(0);
  runner->MutableInputs()->Tag("TICK").packets.push_back(
      mediapipe::Adopt(tick.release()).At(mediapipe::Timestamp(timestamp)));
}

void PushLandmarks(mediapipe::CalculatorRunner* runner, float visibility,
                   int64_t timestamp) {
  runner->MutableInputs()->Tag("NORM_LANDMARKS").packets.push_back(
      mediapipe::Adopt(MakeLandmarks(visibility).release())
          .At(mediapipe::Timestamp(timestamp)));
}

TEST(LandmarksHoldCalculatorTest, PassesConfidentLandmarksThrough) {
  auto runner = MakeRunner();
  for (int64_t ts = 1; ts <= 3; ++ts) {
    PushLandmarks(&runner, /*visibility=*/0.9f, ts);
    PushTick(&runner, ts);
  }

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 3u);
  for (size_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs[i].Timestamp(), mediapipe::Timestamp(i + 1));
    const auto& landmarks =
        outputs[i].Get<mediapipe::NormalizedLandmarkList>();
    ASSERT_EQ(landmarks.landmark_size(), 17);
    EXPECT_FLOAT_EQ(landmarks.landmark(0).visibility(), 0.9f);
  }
}

TEST(LandmarksHoldCalculatorTest, DropsUnconfidentInputWhenNotTracking) {
  // Avg visibility 0.05 < default enter_threshold (0.3): never becomes alive.
  auto runner = MakeRunner();
  PushLandmarks(&runner, /*visibility=*/0.05f, /*timestamp=*/1);
  PushTick(&runner, /*timestamp=*/1);
  PushTick(&runner, /*timestamp=*/2);

  MP_ASSERT_OK(runner.Run());

  EXPECT_EQ(runner.Outputs().Tag("NORM_LANDMARKS").packets.size(), 0u);
}

TEST(LandmarksHoldCalculatorTest, HoldsThenDropsAfterMaxHoldFrames) {
  auto runner = MakeRunner("max_hold_frames: 2");
  // ts 1: confident frame starts tracking.
  PushLandmarks(&runner, /*visibility=*/0.9f, /*timestamp=*/1);
  PushTick(&runner, /*timestamp=*/1);
  // ts 2..5: no landmarks (dropout). Held output expected at ts 2 and 3,
  // nothing afterwards.
  for (int64_t ts = 2; ts <= 5; ++ts) PushTick(&runner, ts);

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 3u);
  EXPECT_EQ(outputs[0].Timestamp(), mediapipe::Timestamp(1));
  EXPECT_EQ(outputs[1].Timestamp(), mediapipe::Timestamp(2));
  EXPECT_EQ(outputs[2].Timestamp(), mediapipe::Timestamp(3));
  // Held packets carry the last confident landmarks.
  for (size_t i = 1; i < outputs.size(); ++i) {
    const auto& landmarks =
        outputs[i].Get<mediapipe::NormalizedLandmarkList>();
    ASSERT_EQ(landmarks.landmark_size(), 17);
    EXPECT_FLOAT_EQ(landmarks.landmark(0).visibility(), 0.9f);
  }
}

TEST(LandmarksHoldCalculatorTest, UnconfidentInputWhileTrackingCountsAsMiss) {
  auto runner = MakeRunner("max_hold_frames: 1");
  PushLandmarks(&runner, /*visibility=*/0.9f, /*timestamp=*/1);
  PushTick(&runner, /*timestamp=*/1);
  // Below the default exit_threshold (0.15) while alive: a held copy is
  // emitted instead of the weak frame.
  PushLandmarks(&runner, /*visibility=*/0.05f, /*timestamp=*/2);
  PushTick(&runner, /*timestamp=*/2);
  // Second consecutive miss exhausts max_hold_frames: nothing emitted.
  PushTick(&runner, /*timestamp=*/3);

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 2u);
  EXPECT_EQ(outputs[1].Timestamp(), mediapipe::Timestamp(2));
  EXPECT_FLOAT_EQ(
      outputs[1].Get<mediapipe::NormalizedLandmarkList>().landmark(0)
          .visibility(),
      0.9f);
}

TEST(LandmarksHoldCalculatorTest, ReEntersTrackingAfterDropout) {
  auto runner = MakeRunner("max_hold_frames: 1");
  PushLandmarks(&runner, /*visibility=*/0.9f, /*timestamp=*/1);
  PushTick(&runner, /*timestamp=*/1);
  PushTick(&runner, /*timestamp=*/2);  // held
  PushTick(&runner, /*timestamp=*/3);  // dropped, tracking resets
  // Confident frame again: tracking restarts.
  PushLandmarks(&runner, /*visibility=*/0.8f, /*timestamp=*/4);
  PushTick(&runner, /*timestamp=*/4);

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 3u);
  EXPECT_EQ(outputs[2].Timestamp(), mediapipe::Timestamp(4));
  EXPECT_FLOAT_EQ(
      outputs[2].Get<mediapipe::NormalizedLandmarkList>().landmark(0)
          .visibility(),
      0.8f);
}

}  // namespace
}  // namespace dsail
