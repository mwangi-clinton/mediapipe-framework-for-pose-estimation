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
constexpr char kTargetSizeTag[] = "TARGET_SIZE";
constexpr int kDefaultTargetSize = 640;
constexpr float kPadVal = 114.0f;
}  // namespace

class GolfPoseDetectorPreprocessingCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag(kImageTag).Set<mediapipe::ImageFrame>();
    cc->Outputs().Tag(kTensorsTag).Set<std::vector<mediapipe::Tensor>>();
    cc->Outputs().Tag(kPadInfoTag).Set<LetterboxPaddingInfo>();
    if (cc->InputSidePackets().HasTag(kTargetSizeTag)) {
      cc->InputSidePackets().Tag(kTargetSizeTag).Set<int>();
    }
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    target_size_ = kDefaultTargetSize;
    if (cc->InputSidePackets().HasTag(kTargetSizeTag)) {
      target_size_ = cc->InputSidePackets().Tag(kTargetSizeTag).Get<int>();
    }
    ABSL_LOG(INFO) << "GolfPoseDetectorPreprocessingCalculator using target size: " << target_size_;
    // Pre-allocate reusable buffers once here instead of every Process() call.
    canvas_ = cv::Mat(target_size_, target_size_, CV_8UC3,
                      cv::Scalar(kPadVal, kPadVal, kPadVal));
    canvas_f_ = cv::Mat(target_size_, target_size_, CV_32FC3);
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

    // IMPORTANT: The reconverted RTMDet model now expects BGR input [0,255] directly.
    // The old model had a GATHER op to convert RGB→BGR internally (one of the 17
    // XNNPack partition boundaries). By feeding BGR here and removing that op from
    // the model, we collapse 17 partitions → ~2, recovering ~40ms per frame.
    //
    // OpenCV's cv::Mat (from ImageFrame) is already in RGB order here (converted
    // in the application). So we need to swap back to BGR for the model.
    // If this calculator is called before BGR→RGB conversion in the app, pass
    // the frame directly without swapping.
    //
    // frame is RGB (from ImageFrame::Format::SRGB). Swap to BGR for the model.
    cv::Mat bgr_frame;
    cv::cvtColor(frame, bgr_frame, cv::COLOR_RGB2BGR);

    // Letterbox calculation
    const float scale = std::min(static_cast<float>(target_size_) / bgr_frame.cols,
                                 static_cast<float>(target_size_) / bgr_frame.rows);
    const int scaled_w = std::max(1, static_cast<int>(std::round(bgr_frame.cols * scale)));
    const int scaled_h = std::max(1, static_cast<int>(std::round(bgr_frame.rows * scale)));
    const int pad_x = (target_size_ - scaled_w) / 2;
    const int pad_y = (target_size_ - scaled_h) / 2;

    LetterboxPaddingInfo pad_info;
    pad_info.orig_width = bgr_frame.cols;
    pad_info.orig_height = bgr_frame.rows;
    pad_info.target_width = target_size_;
    pad_info.target_height = target_size_;
    pad_info.scale = scale;
    pad_info.pad_x = static_cast<float>(pad_x);
    pad_info.pad_y = static_cast<float>(pad_y);

    // Reuse pre-allocated canvas — reset padding regions to kPadVal.
    // Only the border strips need filling; the image ROI will be overwritten.
    canvas_.setTo(cv::Scalar(kPadVal, kPadVal, kPadVal));

    // Resize directly into the ROI inside the reusable canvas.
    cv::Rect roi(pad_x, pad_y, scaled_w, scaled_h);
    cv::resize(bgr_frame, canvas_(roi), cv::Size(scaled_w, scaled_h), 0, 0, cv::INTER_LINEAR);

    // Convert in-place into the reusable float canvas.
    canvas_.convertTo(canvas_f_, CV_32FC3);

    // Allocate output MediaPipe Tensor [1, target_size_, target_size_, 3]
    auto output_tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
    output_tensors->emplace_back(
        mediapipe::Tensor::ElementType::kFloat32,
        mediapipe::Tensor::Shape({1, target_size_, target_size_, 3}));

    auto write_view = output_tensors->back().GetCpuWriteView();
    float* tensor_data = write_view.buffer<float>();

    if (canvas_f_.isContinuous()) {
      std::memcpy(tensor_data, canvas_f_.ptr<float>(),
                  target_size_ * target_size_ * 3 * sizeof(float));
    } else {
      for (int row = 0; row < target_size_; ++row) {
        std::memcpy(tensor_data + row * target_size_ * 3,
                    canvas_f_.ptr<float>(row), target_size_ * 3 * sizeof(float));
      }
    }

    cc->Outputs().Tag(kTensorsTag).Add(output_tensors.release(), cc->InputTimestamp());
    cc->Outputs().Tag(kPadInfoTag).AddPacket(
        mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info).At(cc->InputTimestamp()));

    return absl::OkStatus();
  }

 private:
  int target_size_ = kDefaultTargetSize;
  // Preallocated reusable buffers — avoids heap allocation on every frame.
  cv::Mat canvas_;    // uint8 letterboxed image [target_size_ x target_size_ x 3]
  cv::Mat canvas_f_;  // float32 version of canvas_
};

REGISTER_CALCULATOR(GolfPoseDetectorPreprocessingCalculator);

}  // namespace dsail
