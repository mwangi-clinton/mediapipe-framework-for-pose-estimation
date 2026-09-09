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

#include "custom/calculators/postprocessing/keypoint_decoding_calculator.h"
#include "custom/calculators/postprocessing/keypoint_utils.h"

#include <vector>
#include <array>
#include <cmath>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(KeypointUtilsTest, GetMaxPredsBasic) {
  const int N = 1;
  const int K = 1;
  const int H = 4;
  const int W = 4;

  // Create a 4x4 heatmap with peak at (2, 1) -> row 1, col 2
  std::vector<float> data(N * K * H * W, 0.0f);
  data[1 * W + 2] = 0.95f;

  pose::Heatmaps hm{data.data(), N, K, H, W};

  std::vector<std::array<float, 2>> preds;
  std::vector<float> maxvals;

  MP_ASSERT_OK(pose::GetMaxPreds(hm, preds, maxvals));

  ASSERT_EQ(preds.size(), 1u);
  ASSERT_EQ(maxvals.size(), 1u);
  EXPECT_FLOAT_EQ(preds[0][0], 2.0f);
  EXPECT_FLOAT_EQ(preds[0][1], 1.0f);
  EXPECT_FLOAT_EQ(maxvals[0], 0.95f);
}

TEST(KeypointUtilsTest, TransformPredsBasic) {
  std::vector<std::array<float, 2>> coords = {{24.0f, 32.0f}};
  std::array<float, 2> center = {100.0f, 100.0f};
  std::array<float, 2> scale = {1.0f, 1.0f}; // 200x200 crop in image
  std::array<int, 2> output_size = {48, 64};

  pose::TransformPreds(coords, center, scale, output_size, /*use_udp=*/true);

  // With use_udp=true, scale_x = 200 / (48-1) = 200/47, scale_y = 200 / (64-1) = 200/63
  // 24 * (200/47) + 100 - 100 = 102.1276
  // 32 * (200/63) + 100 - 100 = 101.5873
  EXPECT_NEAR(coords[0][0], 102.1276f, 1e-3f);
  EXPECT_NEAR(coords[0][1], 101.5873f, 1e-3f);
}

TEST(KeypointDecodingCalculatorTest, ProcessSinglePerson) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "KeypointDecodingCalculator"
    input_stream: "TENSORS:tensors"
    input_stream: "CENTERS:centers"
    input_stream: "SCALES:scales"
    output_stream: "POSE_LANDMARKS:pose_landmarks"
  )");

  const int N = 1;
  const int H = 64;
  const int W = 48;
  const int K = 17;

  // Create NHWC tensor: [1, 64, 48, 17]
  mediapipe::Tensor hm_tensor(
      mediapipe::Tensor::ElementType::kFloat32,
      mediapipe::Tensor::Shape({N, H, W, K}));

  {
    auto view = hm_tensor.GetCpuWriteView();
    float* ptr = view.buffer<float>();
    std::fill(ptr, ptr + N * H * W * K, 0.0f);
    // Put peak for keypoint 0 at (h=32, w=24)
    ptr[((32 * W + 24) * K) + 0] = 0.99f;
  }

  auto input_tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
  input_tensors->push_back(std::move(hm_tensor));

  auto centers = std::make_unique<std::vector<float>>(std::vector<float>{100.0f, 100.0f});
  auto scales = std::make_unique<std::vector<float>>(std::vector<float>{1.0f, 1.0f});

  runner.MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(input_tensors.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("CENTERS").packets.push_back(
      mediapipe::Adopt(centers.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("SCALES").packets.push_back(
      mediapipe::Adopt(scales.release()).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("POSE_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 1u);

  const auto& landmarks_vec = outputs[0].Get<std::vector<mediapipe::LandmarkList>>();
  ASSERT_EQ(landmarks_vec.size(), 1u);
  const auto& landmarks = landmarks_vec[0];
  ASSERT_EQ(landmarks.landmark_size(), 17);

  // Keypoint 0 should have high visibility and non-zero coords
  EXPECT_NEAR(landmarks.landmark(0).visibility(), 0.99f, 1e-3f);
  EXPECT_GT(landmarks.landmark(0).x(), 0.0f);
  EXPECT_GT(landmarks.landmark(0).y(), 0.0f);
}

}  // namespace
}  // namespace dsail
