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
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "custom/calculators/golfpose/letterbox_padding_info.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/opencv_core_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"

namespace dsail {

namespace {
constexpr char kImageTag[] = "IMAGE";
constexpr char kTensorsTag[] = "TENSORS";
constexpr char kPadInfoTag[] = "PAD_INFO";
constexpr int kTargetSize = 640;
constexpr float kPadVal = 114.0f;
}  // namespace

class GolfPoseDetectorPreprocessingCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag(kImageTag).Set<mediapipe::ImageFrame>();
    cc->Outputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
    cc->Outputs().Tag(kPadInfoTag).Set<LetterboxPaddingInfo>();
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag(kImageTag).IsEmpty()) {
      return absl::OkStatus();
    }

    const auto& image_frame = cc->Inputs().Tag(kImageTag).Get<mediapipe::ImageFrame>();
    cv::Mat frame = mediapipe::formats::MatView(&image_frame);
    const int img_w = frame.cols;
    const int img_h = frame.rows;

    if (img_w <= 0 || img_h <= 0) {
      return absl::InvalidArgumentError("Invalid image frame dimensions.");
    }

    // Letterbox calculation
    const float scale = std::min(static_cast<float>(kTargetSize) / img_w,
                                 static_cast<float>(kTargetSize) / img_h);
    const int scaled_w = std::max(1, static_cast<int>(std::round(img_w * scale)));
    const int scaled_h = std::max(1, static_cast<int>(std::round(img_h * scale)));
    const int pad_x = (kTargetSize - scaled_w) / 2;
    const int pad_y = (kTargetSize - scaled_h) / 2;

    LetterboxPaddingInfo pad_info;
    pad_info.orig_width = img_w;
    pad_info.orig_height = img_h;
    pad_info.target_width = kTargetSize;
    pad_info.target_height = kTargetSize;
    pad_info.scale = scale;
    pad_info.pad_x = static_cast<float>(pad_x);
    pad_info.pad_y = static_cast<float>(pad_y);

    // Create 640x640 canvas filled with YOLOX pad color (114)
    cv::Mat canvas(kTargetSize, kTargetSize, CV_8UC3,
                   cv::Scalar(kPadVal, kPadVal, kPadVal));

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(scaled_w, scaled_h), 0, 0, cv::INTER_LINEAR);

    // Copy resized image into center of canvas
    cv::Rect roi(pad_x, pad_y, scaled_w, scaled_h);
    resized.copyTo(canvas(roi));

    // Convert to Float32 in range [0, 255]
    cv::Mat canvas_f;
    canvas.convertTo(canvas_f, CV_32FC3);

    // Allocate output MediaPipe Tensor [1, 640, 640, 3]
    auto output_tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
    output_tensors->emplace_back(
        mediapipe::Tensor::ElementType::kFloat32,
        mediapipe::Tensor::Shape({1, kTargetSize, kTargetSize, 3}));

    auto write_view = output_tensors->back().GetCpuWriteView();
    float* tensor_data = write_view.buffer<float>();

    if (canvas_f.isContinuous()) {
      std::memcpy(tensor_data, canvas_f.ptr<float>(),
                  kTargetSize * kTargetSize * 3 * sizeof(float));
    } else {
      for (int row = 0; row < kTargetSize; ++row) {
        std::memcpy(tensor_data + row * kTargetSize * 3,
                    canvas_f.ptr<float>(row), kTargetSize * 3 * sizeof(float));
      }
    }

    cc->Outputs().Tag(kTensorsTag).Add(output_tensors.release(), cc->InputTimestamp());
    cc->Outputs().Tag(kPadInfoTag).AddPacket(
        mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info).At(cc->InputTimestamp()));

    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(GolfPoseDetectorPreprocessingCalculator);

}  // namespace dsail
