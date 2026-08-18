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

#include <algorithm>
#include <memory>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/opencv_core_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/ret_check.h"
#include "mediapipe/framework/port/status.h"

namespace dsail {

namespace {
constexpr char kImageTag[]        = "IMAGE";
constexpr char kDetectionsTag[]   = "DETECTIONS";
constexpr char kTensorsTag[]      = "TENSORS";
constexpr char kCentersTag[]      = "CENTERS";
constexpr char kScalesTag[]       = "SCALES";
constexpr char kTargetWidthTag[]  = "TARGET_WIDTH";
constexpr char kTargetHeightTag[] = "TARGET_HEIGHT";
}  // namespace

REGISTER_CALCULATOR(UDPPreprocessingCalculator);


// static
absl::Status UDPPreprocessingCalculator::GetContract(
    mediapipe::CalculatorContract* cc) {
  cc->Inputs().Tag(kImageTag).Set<mediapipe::ImageFrame>();
  cc->Inputs()
      .Tag(kDetectionsTag)
      .Set<std::vector<mediapipe::Detection>>();

  // Output streams
  cc->Outputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
  cc->Outputs().Tag(kCentersTag).Set<std::vector<float>>();
  cc->Outputs().Tag(kScalesTag).Set<std::vector<float>>();

  // Optional side packets for dynamic target size.
  // If not provided, the defaults set in Open() are used.
  if (cc->InputSidePackets().HasTag(kTargetWidthTag)) {
    cc->InputSidePackets().Tag(kTargetWidthTag).Set<int>();
  }
  if (cc->InputSidePackets().HasTag(kTargetHeightTag)) {
    cc->InputSidePackets().Tag(kTargetHeightTag).Set<int>();
  }

  return absl::OkStatus();
}

absl::Status UDPPreprocessingCalculator::Open(
    mediapipe::CalculatorContext* cc) {
  cc->SetOffset(mediapipe::TimestampDiff(0));

  if (cc->InputSidePackets().HasTag(kTargetWidthTag)) {
    target_width_ =
        cc->InputSidePackets().Tag(kTargetWidthTag).Get<int>();
  }
  if (cc->InputSidePackets().HasTag(kTargetHeightTag)) {
    target_height_ =
        cc->InputSidePackets().Tag(kTargetHeightTag).Get<int>();
  }

  ABSL_LOG(INFO) << "UDPPreprocessingCalculator::Open — target_size=("
                 << target_width_ << " x " << target_height_ << ")";
  return absl::OkStatus();
}


absl::Status UDPPreprocessingCalculator::Process(
    mediapipe::CalculatorContext* cc) {
  if (cc->Inputs().Tag(kImageTag).IsEmpty() ||
      cc->Inputs().Tag(kDetectionsTag).IsEmpty()) {
    ABSL_DLOG(WARNING) << "UDPPreprocessingCalculator: empty input packet.";
    return absl::OkStatus();
  }

  const auto& image_frame =
      cc->Inputs().Tag(kImageTag).Get<mediapipe::ImageFrame>();
  const auto& detections =
      cc->Inputs()
          .Tag(kDetectionsTag)
          .Get<std::vector<mediapipe::Detection>>();

  cv::Mat frame = mediapipe::formats::MatView(&image_frame);
  const int img_h = frame.rows;
  const int img_w = frame.cols;
  const int N = static_cast<int>(detections.size());

  if (N == 0) {
    ABSL_DLOG(INFO) << "UDPPreprocessingCalculator: no detections, "
                       "emitting empty outputs.";
    cc->Outputs()
        .Tag(kTensorsTag)
        .Add(new std::vector<mediapipe::Tensor>(), cc->InputTimestamp());
    cc->Outputs()
        .Tag(kCentersTag)
        .Add(new std::vector<float>(), cc->InputTimestamp());
    cc->Outputs()
        .Tag(kScalesTag)
        .Add(new std::vector<float>(), cc->InputTimestamp());
    return absl::OkStatus();
  }

  const int C = 3;  // RGB
  const int H = target_height_;
  const int W = target_width_;

  mediapipe::Tensor batch_tensor(
      mediapipe::Tensor::ElementType::kFloat32,
      mediapipe::Tensor::Shape({N, H, W, C}));

  auto cpu_write_view = batch_tensor.GetCpuWriteView();
  float* batch_data = cpu_write_view.buffer<float>();

  auto centers_out = std::make_unique<std::vector<float>>();
  auto scales_out  = std::make_unique<std::vector<float>>();
  centers_out->reserve(N * 2);
  scales_out->reserve(N * 2);

  for (int i = 0; i < N; ++i) {
    const auto& det = detections[i];

    RET_CHECK(det.location_data().has_relative_bounding_box())
        << "Detection " << i << " lacks RelativeBoundingBox.";

    const auto& rbb = det.location_data().relative_bounding_box();

    float x1_f = rbb.xmin() * img_w;
    float y1_f = rbb.ymin() * img_h;
    float w_f  = rbb.width() * img_w;
    float h_f  = rbb.height() * img_h;
    float x2_f = x1_f + w_f;
    float y2_f = y1_f + h_f;

    float cx = x1_f + w_f * 0.5f;
    float cy = y1_f + h_f * 0.5f;
    float sx = w_f / 200.0f;
    float sy = h_f / 200.0f;
    centers_out->push_back(cx);
    centers_out->push_back(cy);
    scales_out->push_back(sx);
    scales_out->push_back(sy);

    // Clamp bbox to image bounds.
    int x1 = std::max(0, static_cast<int>(std::round(x1_f)));
    int y1 = std::max(0, static_cast<int>(std::round(y1_f)));
    int x2 = std::min(img_w, static_cast<int>(std::round(x2_f)));
    int y2 = std::min(img_h, static_cast<int>(std::round(y2_f)));

    if (x2 <= x1 || y2 <= y1) {
      ABSL_LOG(WARNING) << "Detection " << i
                        << " bbox collapsed after clamping: ("
                        << x1 << "," << y1 << ")-(" << x2 << "," << y2
                        << "). Filling with zeros.";
      std::fill(batch_data + i * H * W * C,
                batch_data + (i + 1) * H * W * C, 0.0f);
      continue;
    }

    cv::Mat cropped = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));

    cv::Mat resized;
    cv::resize(cropped, resized, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
    float* person_slice = batch_data + i * H * W * C;
    for (int row = 0; row < H; ++row) {
      const uint8_t* src_row = resized.ptr<uint8_t>(row);
      float* dst_row = person_slice + row * W * C;
      for (int col = 0; col < W; ++col) {
        dst_row[col * C + 0] = src_row[col * C + 0] / 255.0f;
        dst_row[col * C + 1] = src_row[col * C + 1] / 255.0f;
        dst_row[col * C + 2] = src_row[col * C + 2] / 255.0f;
      }
    }
  }

  ABSL_DLOG(INFO) << "UDPPreprocessingCalculator: processed " << N
                  << " person(s) into tensor [" << N << "," << H << ","
                  << W << "," << C << "].";


  auto tensors_out = std::make_unique<std::vector<mediapipe::Tensor>>();
  tensors_out->push_back(std::move(batch_tensor));

  cc->Outputs()
      .Tag(kTensorsTag)
      .Add(tensors_out.release(), cc->InputTimestamp());
  cc->Outputs()
      .Tag(kCentersTag)
      .Add(centers_out.release(), cc->InputTimestamp());
  cc->Outputs()
      .Tag(kScalesTag)
      .Add(scales_out.release(), cc->InputTimestamp());

  return absl::OkStatus();
}


absl::Status UDPPreprocessingCalculator::Close(
    mediapipe::CalculatorContext* cc) {
  ABSL_LOG(INFO) << "UDPPreprocessingCalculator::Close";
  return absl::OkStatus();
}

}  // namespace dsail
