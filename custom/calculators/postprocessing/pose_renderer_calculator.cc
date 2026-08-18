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

#include <vector>
#include <memory>

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/ret_check.h"

namespace dsail {

class PoseRendererCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag("IMAGE").Set<mediapipe::ImageFrame>();
    cc->Inputs().Tag("POSE_LANDMARKS").Set<std::vector<mediapipe::LandmarkList>>();
    cc->Outputs().Tag("IMAGE").Set<mediapipe::ImageFrame>();
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag("IMAGE").IsEmpty()) {
      return absl::OkStatus();
    }

    const auto& image_frame = cc->Inputs().Tag("IMAGE").Get<mediapipe::ImageFrame>();
    
    // Create an output image frame
    auto output_frame = std::make_unique<mediapipe::ImageFrame>(
        image_frame.Format(), image_frame.Width(), image_frame.Height());
        
    cv::Mat src_mat = mediapipe::formats::MatView(&image_frame);
    cv::Mat dst_mat = mediapipe::formats::MatView(output_frame.get());
    src_mat.copyTo(dst_mat);

    if (!cc->Inputs().Tag("POSE_LANDMARKS").IsEmpty()) {
      const auto& pose_landmarks = cc->Inputs().Tag("POSE_LANDMARKS").Get<std::vector<mediapipe::LandmarkList>>();
      cv::Mat mat = mediapipe::formats::MatView(output_frame.get());

      // Draw keypoints for each detected person
      for (const auto& landmarks : pose_landmarks) {
        for (int i = 0; i < landmarks.landmark_size(); ++i) {
          const auto& lm = landmarks.landmark(i);
          if (lm.visibility() > 0.3) {
            int x = static_cast<int>(lm.x());
            int y = static_cast<int>(lm.y());
            cv::circle(mat, cv::Point(x, y), 4, cv::Scalar(0, 255, 0), -1);
          }
        }
      }
    }

    cc->Outputs().Tag("IMAGE").Add(output_frame.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(PoseRendererCalculator);

}  // namespace dsail
