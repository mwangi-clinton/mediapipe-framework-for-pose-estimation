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

#include "custom/calculators/pose/periodic_detection_trigger_calculator.h"

#include <memory>
#include <string>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

mediapipe::CalculatorRunner MakeRunner(const std::string& options = "") {
  return mediapipe::CalculatorRunner(
      R"(
    calculator: "PeriodicDetectionTriggerCalculator"
    input_stream: "NORM_RECT:prev_rect"
    input_stream: "TICK:tick"
    output_stream: "ALLOW_DETECTION:allow_detection"
    options: {
      [dsail.PeriodicDetectionTriggerCalculatorOptions.ext] {
      )" +
      options + R"(
      }
    }
  )");
}

void PushTick(mediapipe::CalculatorRunner* runner, int64_t ts) {
  auto tick = std::make_unique<int>(0);
  runner->MutableInputs()->Tag("TICK").packets.push_back(
      mediapipe::Adopt(tick.release()).At(mediapipe::Timestamp(ts)));
}

void PushRect(mediapipe::CalculatorRunner* runner, int64_t ts) {
  auto rect = std::make_unique<mediapipe::NormalizedRect>();
  rect->set_x_center(0.5f);
  rect->set_y_center(0.5f);
  rect->set_width(0.3f);
  rect->set_height(0.6f);
  runner->MutableInputs()->Tag("NORM_RECT").packets.push_back(
      mediapipe::Adopt(rect.release()).At(mediapipe::Timestamp(ts)));
}

TEST(PeriodicDetectionTriggerCalculatorTest,
     TriggersOnEmptyRectAndEveryIntervalFrames) {
  auto runner = MakeRunner("redetect_interval_frames: 2");
  // ts 1: no NORM_RECT -> triggers (true), counter resets to 0.
  PushTick(&runner, 1);
  // ts 2: NORM_RECT present, frames_since=0 < 2 -> false (counter -> 1).
  PushRect(&runner, 2);
  PushTick(&runner, 2);
  // ts 3: NORM_RECT present, frames_since=1 < 2 -> false (counter -> 2).
  PushRect(&runner, 3);
  PushTick(&runner, 3);
  // ts 4: NORM_RECT present, frames_since=2 >= 2 -> true (counter -> 0).
  PushRect(&runner, 4);
  PushTick(&runner, 4);
  // ts 5: NORM_RECT present, frames_since=0 < 2 -> false.
  PushRect(&runner, 5);
  PushTick(&runner, 5);
  // ts 6: NORM_RECT missing (lost track) -> true.
  PushTick(&runner, 6);

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("ALLOW_DETECTION").packets;
  ASSERT_EQ(outputs.size(), 6u);
  const std::vector<bool> expected = {true, false, false, true, false, true};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(outputs[i].Get<bool>(), expected[i]) << "at index " << i;
  }
}

TEST(PeriodicDetectionTriggerCalculatorTest, IntervalZeroAlwaysDetects) {
  auto runner = MakeRunner("redetect_interval_frames: 0");
  for (int64_t ts = 1; ts <= 3; ++ts) {
    PushRect(&runner, ts);
    PushTick(&runner, ts);
  }
  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("ALLOW_DETECTION").packets;
  ASSERT_EQ(outputs.size(), 3u);
  for (const auto& pkt : outputs) {
    EXPECT_TRUE(pkt.Get<bool>());
  }
}

TEST(PeriodicDetectionTriggerCalculatorTest, NegativeIntervalDetectsOnlyOnLoss) {
  auto runner = MakeRunner("redetect_interval_frames: -1");
  PushTick(&runner, 1);  // missing -> true
  for (int64_t ts = 2; ts <= 5; ++ts) {
    PushRect(&runner, ts);
    PushTick(&runner, ts);
  }
  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("ALLOW_DETECTION").packets;
  ASSERT_EQ(outputs.size(), 5u);
  EXPECT_TRUE(outputs[0].Get<bool>());
  for (size_t i = 1; i < outputs.size(); ++i) {
    EXPECT_FALSE(outputs[i].Get<bool>());
  }
}

}  // namespace
}  // namespace dsail
