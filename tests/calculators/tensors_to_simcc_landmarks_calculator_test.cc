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

#include "custom/calculators/pose_inference/tensors_to_simcc_landmarks_calculator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

constexpr int kNumKeypoints = 17;
constexpr int kInputWidth = 192;
constexpr int kInputHeight = 256;
constexpr float kSplitRatio = 2.0f;
constexpr int kXBins = kInputWidth * kSplitRatio;   // 384
constexpr int kYBins = kInputHeight * kSplitRatio;  // 512

mediapipe::Tensor MakeSimCCTensor(int bins, int peak_bin, float peak_logit) {
  mediapipe::Tensor tensor(mediapipe::Tensor::ElementType::kFloat32,
                           mediapipe::Tensor::Shape({1, kNumKeypoints, bins}));
  auto view = tensor.GetCpuWriteView();
  float* ptr = view.buffer<float>();
  std::fill(ptr, ptr + kNumKeypoints * bins, 0.0f);
  for (int k = 0; k < kNumKeypoints; ++k) {
    ptr[k * bins + peak_bin] = peak_logit;
  }
  return tensor;
}

mediapipe::CalculatorRunner MakeRunner(const std::string& extra_options = "") {
  return mediapipe::CalculatorRunner(
      R"(
    calculator: "TensorsToSimCCLandmarksCalculator"
    input_stream: "TENSORS:simcc_tensors"
    output_stream: "NORM_LANDMARKS:crop_landmarks"
    options: {
      [dsail.TensorsToSimCCLandmarksCalculatorOptions.ext] {
        num_keypoints: 17
        simcc_split_ratio: 2.0
        input_width: 192
        input_height: 256
      )" +
      extra_options + R"(
      }
    }
  )");
}

void PushTensors(mediapipe::CalculatorRunner* runner,
                 mediapipe::Tensor x_tensor, mediapipe::Tensor y_tensor,
                 int64_t timestamp = 1) {
  auto input_tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
  input_tensors->push_back(std::move(x_tensor));
  input_tensors->push_back(std::move(y_tensor));
  runner->MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(input_tensors.release())
          .At(mediapipe::Timestamp(timestamp)));
}

TEST(TensorsToSimCCLandmarksCalculatorTest, DecodesArgmaxToNormalizedCoords) {
  const int x_peak = 100;  // x_px = 100 / 2 = 50 -> x = 50 / 192
  const int y_peak = 200;  // y_px = 200 / 2 = 100 -> y = 100 / 256
  auto runner = MakeRunner();
  PushTensors(&runner, MakeSimCCTensor(kXBins, x_peak, 10.0f),
              MakeSimCCTensor(kYBins, y_peak, 10.0f));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 1u);
  const auto& landmarks =
      outputs[0].Get<mediapipe::NormalizedLandmarkList>();
  ASSERT_EQ(landmarks.landmark_size(), kNumKeypoints);
  for (int k = 0; k < kNumKeypoints; ++k) {
    EXPECT_NEAR(landmarks.landmark(k).x(),
                static_cast<float>(x_peak) / kSplitRatio / kInputWidth, 1e-6f);
    EXPECT_NEAR(landmarks.landmark(k).y(),
                static_cast<float>(y_peak) / kSplitRatio / kInputHeight,
                1e-6f);
    EXPECT_FLOAT_EQ(landmarks.landmark(k).z(), 0.0f);
    // One bin at logit 10 vs the rest at 0 -> high softmax confidence.
    EXPECT_GT(landmarks.landmark(k).visibility(), 0.9f);
  }
}

TEST(TensorsToSimCCLandmarksCalculatorTest, DetectsSwappedTensorOrder) {
  // Feed [pred_y, pred_x]: the calculator should identify the order by
  // matching the bin dimension to input_width/height * split_ratio.
  const int x_peak = 50;
  const int y_peak = 300;
  auto runner = MakeRunner();
  PushTensors(&runner, MakeSimCCTensor(kYBins, y_peak, 10.0f),
              MakeSimCCTensor(kXBins, x_peak, 10.0f));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 1u);
  const auto& landmarks =
      outputs[0].Get<mediapipe::NormalizedLandmarkList>();
  ASSERT_EQ(landmarks.landmark_size(), kNumKeypoints);
  EXPECT_NEAR(landmarks.landmark(0).x(),
              static_cast<float>(x_peak) / kSplitRatio / kInputWidth, 1e-6f);
  EXPECT_NEAR(landmarks.landmark(0).y(),
              static_cast<float>(y_peak) / kSplitRatio / kInputHeight, 1e-6f);
}

TEST(TensorsToSimCCLandmarksCalculatorTest, AcceptsRank2Tensors) {
  const int x_peak = 20;
  const int y_peak = 40;
  mediapipe::Tensor x_tensor(
      mediapipe::Tensor::ElementType::kFloat32,
      mediapipe::Tensor::Shape({kNumKeypoints, kXBins}));
  mediapipe::Tensor y_tensor(
      mediapipe::Tensor::ElementType::kFloat32,
      mediapipe::Tensor::Shape({kNumKeypoints, kYBins}));
  {
    auto x_view = x_tensor.GetCpuWriteView();
    float* x_ptr = x_view.buffer<float>();
    std::fill(x_ptr, x_ptr + kNumKeypoints * kXBins, 0.0f);
    auto y_view = y_tensor.GetCpuWriteView();
    float* y_ptr = y_view.buffer<float>();
    std::fill(y_ptr, y_ptr + kNumKeypoints * kYBins, 0.0f);
    for (int k = 0; k < kNumKeypoints; ++k) {
      x_ptr[k * kXBins + x_peak] = 10.0f;
      y_ptr[k * kYBins + y_peak] = 10.0f;
    }
  }

  auto runner = MakeRunner();
  PushTensors(&runner, std::move(x_tensor), std::move(y_tensor));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 1u);
  const auto& landmarks =
      outputs[0].Get<mediapipe::NormalizedLandmarkList>();
  ASSERT_EQ(landmarks.landmark_size(), kNumKeypoints);
  EXPECT_NEAR(landmarks.landmark(0).x(),
              static_cast<float>(x_peak) / kSplitRatio / kInputWidth, 1e-6f);
}

TEST(TensorsToSimCCLandmarksCalculatorTest, AlwaysEmitsEvenOnUniformLogits) {
  // min_avg_visibility is deprecated/inert; tracking-loss hysteresis lives
  // downstream in LandmarksHoldCalculator, so low-confidence frames still emit
  // with low visibility scores.
  auto runner = MakeRunner("min_avg_visibility: 0.5");
  PushTensors(&runner, MakeSimCCTensor(kXBins, 0, 0.0f),
              MakeSimCCTensor(kYBins, 0, 0.0f));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 1u);
  const auto& landmarks =
      outputs[0].Get<mediapipe::NormalizedLandmarkList>();
  EXPECT_LT(landmarks.landmark(0).visibility(), 0.05f);
}

TEST(TensorsToSimCCLandmarksCalculatorTest, VisibilityUsesMinAxisWindowMass) {
  // With all logits 0 and argmax=0, the default window [0..5] covers 6 bins:
  // conf_x = 6 / 384, conf_y = 6 / 512 -> min(conf_x, conf_y) = 6 / 512.
  auto runner = MakeRunner("confidence_window_radius: 5");
  PushTensors(&runner, MakeSimCCTensor(kXBins, 0, 0.0f),
              MakeSimCCTensor(kYBins, 0, 0.0f));

  MP_ASSERT_OK(runner.Run());

  const auto& outputs = runner.Outputs().Tag("NORM_LANDMARKS").packets;
  ASSERT_EQ(outputs.size(), 1u);
  const auto& landmarks =
      outputs[0].Get<mediapipe::NormalizedLandmarkList>();
  const float expected = 6.0f / static_cast<float>(kYBins);
  EXPECT_NEAR(landmarks.landmark(0).visibility(), expected, expected * 1e-4f);
}

TEST(TensorsToSimCCLandmarksCalculatorTest, SoftmaxTemperatureScalesLogits) {
  // Models trained with KLDiscretLoss(beta=10.0) emit ~0.8 peak logits.
  // At temperature=1.0 visibility is ~0.025; at temperature=10.0 it is > 0.4.
  auto runner_t1 = MakeRunner("softmax_temperature: 1.0");
  PushTensors(&runner_t1, MakeSimCCTensor(kXBins, 100, 0.8f),
              MakeSimCCTensor(kYBins, 200, 0.8f));
  MP_ASSERT_OK(runner_t1.Run());
  const float vis_t1 = runner_t1.Outputs()
                           .Tag("NORM_LANDMARKS")
                           .packets[0]
                           .Get<mediapipe::NormalizedLandmarkList>()
                           .landmark(0)
                           .visibility();

  auto runner_t10 = MakeRunner("softmax_temperature: 10.0");
  PushTensors(&runner_t10, MakeSimCCTensor(kXBins, 100, 0.8f),
              MakeSimCCTensor(kYBins, 200, 0.8f));
  MP_ASSERT_OK(runner_t10.Run());
  const float vis_t10 = runner_t10.Outputs()
                            .Tag("NORM_LANDMARKS")
                            .packets[0]
                            .Get<mediapipe::NormalizedLandmarkList>()
                            .landmark(0)
                            .visibility();

  EXPECT_LT(vis_t1, 0.05f);
  EXPECT_GT(vis_t10, 0.4f);
}

}  // namespace
}  // namespace dsail
