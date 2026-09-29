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
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/opencv_core_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(PoseRendererCalculatorTest, RendersSkeletonAndKeypoints) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "PoseRendererCalculator"
    input_stream: "IMAGE:image"
    input_stream: "POSE_LANDMARKS:pose_landmarks"
    output_stream: "IMAGE:output_image"
  )");

  const int width = 320;
  const int height = 240;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, width, height);
  // Fill background with black (0)
  uint8_t* pixel_data = image_frame->MutablePixelData();
  std::fill(pixel_data, pixel_data + width * height * 3, 0);

  // Create mock COCO-17 landmarks for one person
  auto landmarks_list =
      std::make_unique<std::vector<mediapipe::LandmarkList>>();
  mediapipe::LandmarkList person_lms;
  for (int i = 0; i < 17; ++i) {
    auto* lm = person_lms.add_landmark();
    // Keypoints arranged across frame
    lm->set_x(static_cast<float>(100 + i * 5));
    lm->set_y(static_cast<float>(50 + i * 8));
    lm->set_visibility(0.9f);
  }
  landmarks_list->push_back(person_lms);

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("POSE_LANDMARKS").packets.push_back(
      mediapipe::Adopt(landmarks_list.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("IMAGE").packets;
  ASSERT_EQ(outputs.size(), 1u);

  const auto& out_frame = outputs[0].Get<mediapipe::ImageFrame>();
  EXPECT_EQ(out_frame.Width(), width);
  EXPECT_EQ(out_frame.Height(), height);

  // Since skeleton and keypoints were drawn, non-zero pixels must exist
  cv::Mat out_mat = mediapipe::formats::MatView(&out_frame);
  EXPECT_GT(cv::countNonZero(out_mat.reshape(1)), 0);
}

TEST(PoseRendererCalculatorTest, HandlesEmptyLandmarksGracefully) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "PoseRendererCalculator"
    input_stream: "IMAGE:image"
    input_stream: "POSE_LANDMARKS:pose_landmarks"
    output_stream: "IMAGE:output_image"
  )");

  const int width = 320;
  const int height = 240;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, width, height);

  auto empty_landmarks =
      std::make_unique<std::vector<mediapipe::LandmarkList>>();

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("POSE_LANDMARKS").packets.push_back(
      mediapipe::Adopt(empty_landmarks.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("IMAGE").packets;
  ASSERT_EQ(outputs.size(), 1u);
  const auto& out_frame = outputs[0].Get<mediapipe::ImageFrame>();
  EXPECT_EQ(out_frame.Width(), width);
  EXPECT_EQ(out_frame.Height(), height);
}

TEST(PoseRendererCalculatorTest, RendersSingleNormalizedLandmarkList) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "PoseRendererCalculator"
    input_stream: "IMAGE:image"
    input_stream: "NORM_LANDMARK_LIST:pose_landmarks"
    output_stream: "IMAGE:output_image"
  )");

  const int width = 320;
  const int height = 240;
  auto image_frame = std::make_unique<mediapipe::ImageFrame>(
      mediapipe::ImageFormat::SRGB, width, height);
  uint8_t* pixel_data = image_frame->MutablePixelData();
  std::fill(pixel_data, pixel_data + width * height * 3, 0);

  auto landmarks = std::make_unique<mediapipe::NormalizedLandmarkList>();
  for (int i = 0; i < 17; ++i) {
    auto* lm = landmarks->add_landmark();
    lm->set_x(0.1f + 0.04f * i);
    lm->set_y(0.1f + 0.04f * i);
    lm->set_visibility(0.9f);
  }

  runner.MutableInputs()->Tag("IMAGE").packets.push_back(
      mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("NORM_LANDMARK_LIST").packets.push_back(
      mediapipe::Adopt(landmarks.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs2 = runner.Outputs().Tag("IMAGE").packets;
  ASSERT_EQ(outputs2.size(), 1u);
  cv::Mat out_mat =
      mediapipe::formats::MatView(&outputs2[0].Get<mediapipe::ImageFrame>());
  EXPECT_GT(cv::countNonZero(out_mat.reshape(1)), 0);
}

}  // namespace
}  // namespace dsail
