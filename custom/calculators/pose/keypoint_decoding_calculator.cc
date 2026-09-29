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

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "custom/calculators/postprocessing/keypoint_utils.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

namespace {
constexpr char kTensorsTag[]       = "TENSORS";
constexpr char kCentersTag[]       = "CENTERS";
constexpr char kScalesTag[]        = "SCALES";
constexpr char kPoseLandmarksTag[] = "POSE_LANDMARKS";


constexpr int kHeatmapH = 64;
constexpr int kHeatmapW = 48;
constexpr int kNumKeypoints = 17;
}  // namespace

REGISTER_CALCULATOR(KeypointDecodingCalculator);

absl::Status KeypointDecodingCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
  cc->Inputs().Tag(kCentersTag).Set<std::vector<float>>();
  cc->Inputs().Tag(kScalesTag).Set<std::vector<float>>();

  // Output stream
  cc->Outputs()
      .Tag(kPoseLandmarksTag)
      .Set<std::vector<mediapipe::LandmarkList>>();

  return absl::OkStatus();
}


absl::Status KeypointDecodingCalculator::Open(mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  // Read options from the node's options proto if present.
  // For now, we use hard-coded defaults and can extend to a .proto file later.
  // Options are set via member variables; adjust in the constructor or here.
  ABSL_LOG(INFO) << "KeypointDecodingCalculator::Open — "
                 << "use_udp=" << use_udp_
                 << " post_process=" << post_process_
                 << " kernel=" << kernel_
                 << " threshold=" << confidence_threshold_;
  return absl::OkStatus();
}

absl::Status KeypointDecodingCalculator::Process(
    mediapipe::CalculatorContext* cc) {

  if (cc->Inputs().Tag(kTensorsTag).IsEmpty() ||
      cc->Inputs().Tag(kCentersTag).IsEmpty() ||
      cc->Inputs().Tag(kScalesTag).IsEmpty()) {
    ABSL_DLOG(WARNING) << "KeypointDecodingCalculator: empty input packet.";
    return absl::OkStatus();
  }

  const auto& tensors =
      cc->Inputs().Tag(kTensorsTag).Get<std::vector<mediapipe::Tensor>>();
  const auto& centers_flat =
      cc->Inputs().Tag(kCentersTag).Get<std::vector<float>>();
  const auto& scales_flat =
      cc->Inputs().Tag(kScalesTag).Get<std::vector<float>>();

  RET_CHECK(!tensors.empty()) << "TENSORS stream is empty.";

  const mediapipe::Tensor& hm_tensor = tensors[0];
  const auto& shape = hm_tensor.shape().dims;

  // Expect 4D: [N, H, W, K]
  RET_CHECK_EQ(shape.size(), 4u)
      << "Heatmap tensor must be 4D [N, H, W, K], got " << shape.size() << "D";

  const int N = shape[0];
  const int H = shape[1];  // expected: 64
  const int W = shape[2];  // expected: 48
  const int K = shape[3];  // expected: 17

  ABSL_DLOG(INFO) << "Heatmap tensor: N=" << N << " H=" << H
                  << " W=" << W << " K=" << K;

  // Sanity check against compiled-in constants.
  if (H != kHeatmapH || W != kHeatmapW || K != kNumKeypoints) {
    ABSL_LOG(WARNING)
        << "Unexpected heatmap shape: [" << N << "," << H << "," << W << ","
        << K << "] — expected [N," << kHeatmapH << "," << kHeatmapW << ","
        << kNumKeypoints << "]. Proceeding with actual values.";
  }

  auto cpu_view = hm_tensor.GetCpuReadView();
  const float* nhwc_data = cpu_view.buffer<float>();

  std::vector<float> nchw(N * K * H * W);
  for (int n = 0; n < N; ++n) {
    for (int h = 0; h < H; ++h) {
      for (int w = 0; w < W; ++w) {
        for (int k = 0; k < K; ++k) {
          int src = ((n * H + h) * W + w) * K + k;
          int dst = ((n * K + k) * H + h) * W + w;
          nchw[dst] = nhwc_data[src];
        }
      }
    }
  }

  RET_CHECK_EQ(static_cast<int>(centers_flat.size()), N * 2)
      << "CENTERS stream size must be N*2=" << N * 2
      << ", got " << centers_flat.size();
  RET_CHECK_EQ(static_cast<int>(scales_flat.size()), N * 2)
      << "SCALES stream size must be N*2=" << N * 2
      << ", got " << scales_flat.size();

  std::vector<std::array<float, 2>> centers(N);
  std::vector<std::array<float, 2>> scales(N);
  for (int n = 0; n < N; ++n) {
    centers[n] = {centers_flat[n * 2 + 0], centers_flat[n * 2 + 1]};
    scales[n]  = {scales_flat[n * 2 + 0],  scales_flat[n * 2 + 1]};
  }

  pose::Heatmaps hm{nchw.data(), N, K, H, W};

  auto result_or = pose::KeypointsFromHeatmaps(
      hm, centers, scales, use_udp_, post_process_, kernel_, target_type_);
  if (!result_or.ok()) return result_or.status();
  const pose::BatchKeypoints& batch_kps = result_or.value();

  auto landmarks_vec =
      std::make_unique<std::vector<mediapipe::LandmarkList>>();
  landmarks_vec->reserve(N);

  for (int n = 0; n < N; ++n) {
    mediapipe::LandmarkList lm_list;
    for (const auto& kp : batch_kps[n]) {
      if (kp.score < confidence_threshold_) {
        auto* lm = lm_list.add_landmark();
        lm->set_x(0.0f);
        lm->set_y(0.0f);
        lm->set_z(0.0f);
        lm->set_visibility(0.0f);
      } else {
        auto* lm = lm_list.add_landmark();
        lm->set_x(kp.x);
        lm->set_y(kp.y);
        lm->set_z(0.0f);
        lm->set_visibility(kp.score);
      }
    }
    landmarks_vec->push_back(std::move(lm_list));
  }

  cc->Outputs()
      .Tag(kPoseLandmarksTag)
      .Add(landmarks_vec.release(), cc->InputTimestamp());

  return absl::OkStatus();
}


absl::Status KeypointDecodingCalculator::Close(
    mediapipe::CalculatorContext* cc) {
  ABSL_LOG(INFO) << "KeypointDecodingCalculator::Close";
  return absl::OkStatus();
}

}  // namespace dsail
