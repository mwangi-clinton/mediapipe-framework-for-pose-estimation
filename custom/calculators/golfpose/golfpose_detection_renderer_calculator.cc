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
#include <iomanip>
#include <memory>
#include <sstream>
#include <vector>

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"

namespace dsail {

namespace {
constexpr char kImageTag[] = "IMAGE";
constexpr char kDetectionsTag[] = "DETECTIONS";
constexpr char kOutputVideoTag[] = "IMAGE";

// Box styling
const cv::Scalar kBoxColor(0, 230, 115);        // Vibrant green/emerald (SRGB)
const cv::Scalar kLabelBgColor(0, 180, 80);     // Label background
const cv::Scalar kTextColor(255, 255, 255);     // White text
constexpr int kBoxThickness = 2;
constexpr double kFontScale = 0.55;
constexpr int kFontThickness = 1;
}  // namespace

class GolfPoseDetectionRendererCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag(kImageTag).Set<mediapipe::ImageFrame>();
    if (cc->Inputs().HasTag(kDetectionsTag)) {
      cc->Inputs().Tag(kDetectionsTag).Set<std::vector<mediapipe::Detection>>();
    }
    cc->Outputs().Tag(kOutputVideoTag).Set<mediapipe::ImageFrame>();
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
    auto output_frame = std::make_unique<mediapipe::ImageFrame>(
        image_frame.Format(), image_frame.Width(), image_frame.Height());

    cv::Mat src_mat = mediapipe::formats::MatView(&image_frame);
    cv::Mat dst_mat = mediapipe::formats::MatView(output_frame.get());
    src_mat.copyTo(dst_mat);

    if (cc->Inputs().HasTag(kDetectionsTag) && !cc->Inputs().Tag(kDetectionsTag).IsEmpty()) {
      const auto& detections =
          cc->Inputs().Tag(kDetectionsTag).Get<std::vector<mediapipe::Detection>>();

      const int img_w = image_frame.Width();
      const int img_h = image_frame.Height();

      for (const auto& det : detections) {
        if (!det.has_location_data() ||
            (!det.location_data().has_relative_bounding_box() &&
             det.location_data().format() != mediapipe::LocationData::RELATIVE_BOUNDING_BOX)) {
          continue;
        }

        const auto& bb = det.location_data().relative_bounding_box();
        int x1 = static_cast<int>(std::round(bb.xmin() * img_w));
        int y1 = static_cast<int>(std::round(bb.ymin() * img_h));
        int w  = static_cast<int>(std::round(bb.width() * img_w));
        int h  = static_cast<int>(std::round(bb.height() * img_h));

        x1 = std::max(0, std::min(img_w - 1, x1));
        y1 = std::max(0, std::min(img_h - 1, y1));
        int x2 = std::max(0, std::min(img_w - 1, x1 + w));
        int y2 = std::max(0, std::min(img_h - 1, y1 + h));

        // Draw bounding box
        cv::rectangle(dst_mat, cv::Point(x1, y1), cv::Point(x2, y2),
                      kBoxColor, kBoxThickness, cv::LINE_AA);

        // Format label
        std::ostringstream ss;
        ss << "Golfer";
        if (det.score_size() > 0) {
          ss << " " << std::fixed << std::setprecision(0) << (det.score(0) * 100.0f) << "%";
        }
        std::string label = ss.str();

        int baseline = 0;
        cv::Size text_size = cv::getTextSize(
            label, cv::FONT_HERSHEY_SIMPLEX, kFontScale, kFontThickness, &baseline);

        int label_y1 = std::max(0, y1 - text_size.height - 6);
        int label_y2 = y1;
        int label_x2 = std::min(img_w - 1, x1 + text_size.width + 8);

        // Label background rectangle
        cv::rectangle(dst_mat, cv::Point(x1, label_y1), cv::Point(label_x2, label_y2),
                      kLabelBgColor, -1);

        // Label text
        cv::putText(dst_mat, label, cv::Point(x1 + 4, label_y2 - 4),
                    cv::FONT_HERSHEY_SIMPLEX, kFontScale, kTextColor,
                    kFontThickness, cv::LINE_AA);
      }
    }

    cc->Outputs().Tag(kOutputVideoTag).Add(output_frame.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(GolfPoseDetectionRendererCalculator);

}  // namespace dsail
