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

#include "custom/calculators/golfpose/letterbox_padding_info.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(GolfPoseDetectorPreprocessingCalculatorTest, LetterboxOutputDimensionsAndPadding) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "GolfPoseDetectorPreprocessingCalculator"
    input_stream: "IMAGE:image"
    output_stream: "TENSORS:tensors"
    output_stream: "PAD_INFO:pad_info"
  )");

  // 1. Create a 1280x720 image (16:9 aspect ratio)
  const int img_w = 1280;
  const int img_h = 720;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, img_w, img_h);

  // Fill image with 200
  uint8_t* pixel_data = image_frame->MutablePixelData();
  std::fill(pixel_data, pixel_data + img_w * img_h * 3, 200);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  // Verify TENSORS output
  const auto& tensors_pkts = runner.Outputs().Tag("TENSORS").packets;
  ASSERT_EQ(tensors_pkts.size(), 1);
  const auto& tensors = tensors_pkts[0].Get<std::vector<mediapipe::Tensor>>();
  ASSERT_EQ(tensors.size(), 1);

  const auto& tensor = tensors[0];
  EXPECT_EQ(tensor.element_type(), mediapipe::Tensor::ElementType::kFloat32);
  ASSERT_EQ(tensor.shape().dims.size(), 4);
  EXPECT_EQ(tensor.shape().dims[0], 1);
  EXPECT_EQ(tensor.shape().dims[1], 640);
  EXPECT_EQ(tensor.shape().dims[2], 640);
  EXPECT_EQ(tensor.shape().dims[3], 3);

  // Verify PAD_INFO output
  const auto& pad_pkts = runner.Outputs().Tag("PAD_INFO").packets;
  ASSERT_EQ(pad_pkts.size(), 1);
  const auto& pad_info = pad_pkts[0].Get<LetterboxPaddingInfo>();
  EXPECT_EQ(pad_info.orig_width, 1280);
  EXPECT_EQ(pad_info.orig_height, 720);
  EXPECT_EQ(pad_info.target_width, 640);
  EXPECT_EQ(pad_info.target_height, 640);

  // 1280x720 scaled to fit 640x640:
  // scale = 640 / 1280 = 0.5
  // scaled_w = 640, scaled_h = 360
  // pad_x = 0, pad_y = (640 - 360) / 2 = 140
  EXPECT_NEAR(pad_info.scale, 0.5f, 1e-4f);
  EXPECT_NEAR(pad_info.pad_x, 0.0f, 1e-4f);
  EXPECT_NEAR(pad_info.pad_y, 140.0f, 1e-4f);

  // Check padding pixels (at row 0, which is outside the 360 scaled height) have value 114
  auto read_view = tensor.GetCpuReadView();
  const float* data = read_view.buffer<float>();
  EXPECT_NEAR(data[0], 114.0f, 1e-3f);  // R
  EXPECT_NEAR(data[1], 114.0f, 1e-3f);  // G
  EXPECT_NEAR(data[2], 114.0f, 1e-3f);  // B
}

}  // namespace
}  // namespace dsail
