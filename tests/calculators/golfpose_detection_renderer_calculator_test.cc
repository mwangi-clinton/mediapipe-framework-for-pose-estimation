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

#include <algorithm>
#include <memory>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/opencv_core_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(GolfPoseDetectionRendererCalculatorTest, RenderBoundingBoxAndLabel) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "GolfPoseDetectionRendererCalculator"
    input_stream: "IMAGE:image"
    input_stream: "DETECTIONS:detections"
    output_stream: "IMAGE:output_image"
  )");

  const int img_w = 640;
  const int img_h = 480;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, img_w, img_h);
  uint8_t* pixel_data = image_frame->MutablePixelData();
  std::fill(pixel_data, pixel_data + img_w * img_h * 3, 0);  // Black background

  auto detections = std::make_unique<std::vector<mediapipe::Detection>>();
  mediapipe::Detection det;
  det.add_score(0.92f);
  det.add_label("golfer");
  auto* loc = det.mutable_location_data();
  loc->set_format(mediapipe::LocationData::RELATIVE_BOUNDING_BOX);
  auto* rbb = loc->mutable_relative_bounding_box();
  rbb->set_xmin(0.2f);
  rbb->set_ymin(0.2f);
  rbb->set_width(0.4f);
  rbb->set_height(0.5f);
  detections->push_back(det);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("DETECTIONS").packets.push_back(
      mediapipe::Adopt(detections.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& out_pkts = runner.Outputs().Tag("IMAGE").packets;
  ASSERT_EQ(out_pkts.size(), 1);
  const auto& output_frame = out_pkts[0].Get<mediapipe::ImageFrame>();
  EXPECT_EQ(output_frame.Width(), img_w);
  EXPECT_EQ(output_frame.Height(), img_h);

  // Check that drawing occurred: some pixels must be non-zero (drawn green/white)
  cv::Mat out_mat = mediapipe::formats::MatView(&output_frame);
  cv::Mat gray;
  cv::cvtColor(out_mat, gray, cv::COLOR_RGB2GRAY);
  int non_zero = cv::countNonZero(gray > 0);
  EXPECT_GT(non_zero, 50);
}

}  // namespace
}  // namespace dsail
