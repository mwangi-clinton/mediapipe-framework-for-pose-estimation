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

#include <memory>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(FullImageRectCalculatorTest, EmitsNormalizedRectCoveringFullImage) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "FullImageRectCalculator"
    input_stream: "IMAGE:image"
    output_stream: "NORM_RECTS:norm_rects"
  )");

  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, 640, 480);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_RECTS").packets;
  ASSERT_EQ(outputs.size(), 1u);

  const auto& rects = outputs[0].Get<std::vector<mediapipe::NormalizedRect>>();
  ASSERT_EQ(rects.size(), 1u);

  EXPECT_FLOAT_EQ(rects[0].x_center(), 0.5f);
  EXPECT_FLOAT_EQ(rects[0].y_center(), 0.5f);
  EXPECT_FLOAT_EQ(rects[0].width(), 1.0f);
  EXPECT_FLOAT_EQ(rects[0].height(), 1.0f);
  EXPECT_FLOAT_EQ(rects[0].rotation(), 0.0f);
}

}  // namespace
}  // namespace dsail
