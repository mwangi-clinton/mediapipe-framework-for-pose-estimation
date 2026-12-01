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

#include "custom/calculators/pose/roi_reconcile_calculator.h"

#include <memory>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

mediapipe::CalculatorRunner MakeRunner() {
  return mediapipe::CalculatorRunner(R"(
    calculator: "RoiReconcileCalculator"
    input_stream: "DETECTION_RECT:det_rect"
    input_stream: "DETECTION_RAN:det_ran"
    input_stream: "PREV_RECT:prev_rect"
    output_stream: "NORM_RECT:out_rect"
  )");
}

void PushRect(mediapipe::CalculatorRunner* runner, const char* tag, float cx,
              int64_t ts) {
  auto rect = std::make_unique<mediapipe::NormalizedRect>();
  rect->set_x_center(cx);
  rect->set_y_center(0.5f);
  rect->set_width(0.3f);
  rect->set_height(0.6f);
  runner->MutableInputs()->Tag(tag).packets.push_back(
      mediapipe::Adopt(rect.release()).At(mediapipe::Timestamp(ts)));
}

void PushRan(mediapipe::CalculatorRunner* runner, bool ran, int64_t ts) {
  auto flag = std::make_unique<bool>(ran);
  runner->MutableInputs()->Tag("DETECTION_RAN").packets.push_back(
      mediapipe::Adopt(flag.release()).At(mediapipe::Timestamp(ts)));
}

TEST(RoiReconcileCalculatorTest, PrefersDetectionAndClearsWhenNoPersonSeen) {
  auto runner = MakeRunner();

  // ts 1: detector ran and found person at cx=0.4 -> emits 0.4.
  PushRan(&runner, true, 1);
  PushRect(&runner, "DETECTION_RECT", 0.4f, 1);

  // ts 2: detector skipped -> passes PREV_RECT cx=0.42.
  PushRan(&runner, false, 2);
  PushRect(&runner, "PREV_RECT", 0.42f, 2);

  // ts 3: keyframe detector ran and found person at cx=0.45 while PREV_RECT
  // was 0.43 -> snaps to DETECTION_RECT cx=0.45.
  PushRan(&runner, true, 3);
  PushRect(&runner, "DETECTION_RECT", 0.45f, 3);
  PushRect(&runner, "PREV_RECT", 0.43f, 3);

  // ts 4: keyframe detector ran and found NO person even though PREV_RECT
  // exists -> must emit NOTHING (prevents stale background lock).
  PushRan(&runner, true, 4);
  PushRect(&runner, "PREV_RECT", 0.46f, 4);

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_RECT").packets;
  ASSERT_EQ(outputs.size(), 3u);
  EXPECT_EQ(outputs[0].Timestamp(), mediapipe::Timestamp(1));
  EXPECT_FLOAT_EQ(outputs[0].Get<mediapipe::NormalizedRect>().x_center(), 0.4f);
  EXPECT_EQ(outputs[1].Timestamp(), mediapipe::Timestamp(2));
  EXPECT_FLOAT_EQ(outputs[1].Get<mediapipe::NormalizedRect>().x_center(),
                  0.42f);
  EXPECT_EQ(outputs[2].Timestamp(), mediapipe::Timestamp(3));
  EXPECT_FLOAT_EQ(outputs[2].Get<mediapipe::NormalizedRect>().x_center(),
                  0.45f);
}

}  // namespace
}  // namespace dsail
