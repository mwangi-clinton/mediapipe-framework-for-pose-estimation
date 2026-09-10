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

#include "custom/calculators/preprocessing/udp_preprocessing_calculator.h"

#include <vector>
#include <memory>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(UDPPreprocessingCalculatorTest, ProcessFrameWithDetections) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "UDPPreprocessingCalculator"
    input_stream: "IMAGE:image"
    input_stream: "NORM_RECTS:norm_rects"
    output_stream: "TENSORS:tensors"
    output_stream: "CENTERS:centers"
    output_stream: "SCALES:scales"
  )");

  // 1. Create a dummy image (640x480 RGB)
  const int img_w = 640;
  const int img_h = 480;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, img_w, img_h);
  // Fill image with test pattern (all 128)
  uint8_t* pixel_data = image_frame->MutablePixelData();
  std::fill(pixel_data, pixel_data + img_w * img_h * 3, 128);

  // 2. Create a dummy person normalized rect (center=(0.45, 0.5), w=0.5, h=0.8)
  auto norm_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
  mediapipe::NormalizedRect rect;
  rect.set_x_center(0.45f);
  rect.set_y_center(0.50f);
  rect.set_width(0.5f);
  rect.set_height(0.8f);
  rect.set_rotation(0.0f);
  norm_rects->push_back(rect);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("NORM_RECTS").packets.push_back(
      mediapipe::Adopt(norm_rects.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  // Check outputs
  const auto& tensors_pkts = runner.Outputs().Tag("TENSORS").packets;
  const auto& centers_pkts = runner.Outputs().Tag("CENTERS").packets;
  const auto& scales_pkts  = runner.Outputs().Tag("SCALES").packets;

  ASSERT_EQ(tensors_pkts.size(), 1u);
  ASSERT_EQ(centers_pkts.size(), 1u);
  ASSERT_EQ(scales_pkts.size(), 1u);

  const auto& tensors = tensors_pkts[0].Get<std::vector<mediapipe::Tensor>>();
  ASSERT_EQ(tensors.size(), 1u);
  // Default target shape: [N=1, H=256, W=192, C=3]
  EXPECT_EQ(tensors[0].shape().dims[0], 1);
  EXPECT_EQ(tensors[0].shape().dims[1], 256);
  EXPECT_EQ(tensors[0].shape().dims[2], 192);
  EXPECT_EQ(tensors[0].shape().dims[3], 3);

  const auto& centers = centers_pkts[0].Get<std::vector<float>>();
  // Center x = (0.2 + 0.5*0.5) * 640 = 0.45 * 640 = 288
  // Center y = (0.1 + 0.8*0.5) * 480 = 0.5 * 480 = 240
  ASSERT_EQ(centers.size(), 2u);
  EXPECT_FLOAT_EQ(centers[0], 288.0f);
  EXPECT_FLOAT_EQ(centers[1], 240.0f);

  const auto& scales = scales_pkts[0].Get<std::vector<float>>();
  // Scale w = 0.5 * 640 / 200 = 320 / 200 = 1.6
  // Scale h = 0.8 * 480 / 200 = 384 / 200 = 1.92
  ASSERT_EQ(scales.size(), 2u);
  EXPECT_FLOAT_EQ(scales[0], 1.6f);
  EXPECT_FLOAT_EQ(scales[1], 1.92f);
}

TEST(UDPPreprocessingCalculatorTest, EmptyNormRectsProducesEmptyOutputs) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "UDPPreprocessingCalculator"
    input_stream: "IMAGE:image"
    input_stream: "NORM_RECTS:norm_rects"
    output_stream: "TENSORS:tensors"
    output_stream: "CENTERS:centers"
    output_stream: "SCALES:scales"
  )");

  const int img_w = 640;
  const int img_h = 480;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, img_w, img_h);
  auto norm_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("NORM_RECTS").packets.push_back(
      mediapipe::Adopt(norm_rects.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& tensors_pkts = runner.Outputs().Tag("TENSORS").packets;
  const auto& centers_pkts = runner.Outputs().Tag("CENTERS").packets;
  const auto& scales_pkts  = runner.Outputs().Tag("SCALES").packets;

  ASSERT_EQ(tensors_pkts.size(), 1u);
  ASSERT_EQ(centers_pkts.size(), 1u);
  ASSERT_EQ(scales_pkts.size(), 1u);

  EXPECT_TRUE(tensors_pkts[0].Get<std::vector<mediapipe::Tensor>>().empty());
  EXPECT_TRUE(centers_pkts[0].Get<std::vector<float>>().empty());
  EXPECT_TRUE(scales_pkts[0].Get<std::vector<float>>().empty());
}

TEST(UDPPreprocessingCalculatorTest, MultipleDetectionsBatch) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "UDPPreprocessingCalculator"
    input_stream: "IMAGE:image"
    input_stream: "NORM_RECTS:norm_rects"
    output_stream: "TENSORS:tensors"
    output_stream: "CENTERS:centers"
    output_stream: "SCALES:scales"
  )");

  const int img_w = 640;
  const int img_h = 480;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, img_w, img_h);

  auto norm_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
  // Person 1
  mediapipe::NormalizedRect r1;
  r1.set_x_center(0.3f);
  r1.set_y_center(0.4f);
  r1.set_width(0.2f);
  r1.set_height(0.6f);
  norm_rects->push_back(r1);

  // Person 2
  mediapipe::NormalizedRect r2;
  r2.set_x_center(0.7f);
  r2.set_y_center(0.5f);
  r2.set_width(0.4f);
  r2.set_height(0.5f);
  norm_rects->push_back(r2);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("NORM_RECTS").packets.push_back(
      mediapipe::Adopt(norm_rects.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& tensors_pkts = runner.Outputs().Tag("TENSORS").packets;
  const auto& centers_pkts = runner.Outputs().Tag("CENTERS").packets;
  const auto& scales_pkts  = runner.Outputs().Tag("SCALES").packets;

  ASSERT_EQ(tensors_pkts.size(), 1u);
  const auto& tensors = tensors_pkts[0].Get<std::vector<mediapipe::Tensor>>();
  ASSERT_EQ(tensors.size(), 1u);
  EXPECT_EQ(tensors[0].shape().dims[0], 2);  // Batch size 2
  EXPECT_EQ(tensors[0].shape().dims[1], 256);
  EXPECT_EQ(tensors[0].shape().dims[2], 192);
  EXPECT_EQ(tensors[0].shape().dims[3], 3);

  const auto& centers = centers_pkts[0].Get<std::vector<float>>();
  ASSERT_EQ(centers.size(), 4u);

  const auto& scales = scales_pkts[0].Get<std::vector<float>>();
  ASSERT_EQ(scales.size(), 4u);
}

TEST(UDPPreprocessingCalculatorTest, CustomTargetDimensionsSidePackets) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "UDPPreprocessingCalculator"
    input_stream: "IMAGE:image"
    input_stream: "NORM_RECTS:norm_rects"
    input_side_packet: "TARGET_WIDTH:target_w"
    input_side_packet: "TARGET_HEIGHT:target_h"
    output_stream: "TENSORS:tensors"
    output_stream: "CENTERS:centers"
    output_stream: "SCALES:scales"
  )");

  runner.MutableSidePackets()->Tag("TARGET_WIDTH") = mediapipe::MakePacket<int>(128);
  runner.MutableSidePackets()->Tag("TARGET_HEIGHT") = mediapipe::MakePacket<int>(160);

  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, 640, 480);
  auto norm_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
  mediapipe::NormalizedRect rect;
  rect.set_x_center(0.5f);
  rect.set_y_center(0.5f);
  rect.set_width(0.5f);
  rect.set_height(0.5f);
  norm_rects->push_back(rect);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("NORM_RECTS").packets.push_back(
      mediapipe::Adopt(norm_rects.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& tensors_pkts = runner.Outputs().Tag("TENSORS").packets;
  ASSERT_EQ(tensors_pkts.size(), 1u);
  const auto& tensors = tensors_pkts[0].Get<std::vector<mediapipe::Tensor>>();
  ASSERT_EQ(tensors.size(), 1u);
  EXPECT_EQ(tensors[0].shape().dims[0], 1);
  EXPECT_EQ(tensors[0].shape().dims[1], 160);
  EXPECT_EQ(tensors[0].shape().dims[2], 128);
  EXPECT_EQ(tensors[0].shape().dims[3], 3);
}

TEST(UDPPreprocessingCalculatorTest, ClampedBBoxBeyondBounds) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "UDPPreprocessingCalculator"
    input_stream: "IMAGE:image"
    input_stream: "NORM_RECTS:norm_rects"
    output_stream: "TENSORS:tensors"
    output_stream: "CENTERS:centers"
    output_stream: "SCALES:scales"
  )");

  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, 640, 480);
  auto norm_rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
  // Box crossing right edge of image
  mediapipe::NormalizedRect rect;
  rect.set_x_center(0.95f);
  rect.set_y_center(0.5f);
  rect.set_width(0.4f);
  rect.set_height(0.5f);
  norm_rects->push_back(rect);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("NORM_RECTS").packets.push_back(
      mediapipe::Adopt(norm_rects.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& tensors_pkts = runner.Outputs().Tag("TENSORS").packets;
  ASSERT_EQ(tensors_pkts.size(), 1u);
  const auto& tensors = tensors_pkts[0].Get<std::vector<mediapipe::Tensor>>();
  ASSERT_EQ(tensors.size(), 1u);
  EXPECT_EQ(tensors[0].shape().dims[0], 1);
}

}  // namespace
}  // namespace dsail
