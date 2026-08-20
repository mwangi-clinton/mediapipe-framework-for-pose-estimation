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

#include <utility>
#include <vector>
#include <memory>

#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/ret_check.h"

namespace dsail {

namespace {

// Minimum landmark visibility for a keypoint (or bone endpoint) to be drawn.
constexpr float kVisibilityThreshold = 0.3f;

// COCO-17 skeleton connections (pairs of landmark indices).
constexpr std::pair<int, int> kPoseConnections[] = {
    // Face.
    {0, 1}, {0, 2}, {1, 3}, {2, 4},
    // Arms.
    {5, 7}, {7, 9}, {6, 8}, {8, 10},
    // Torso.
    {5, 6}, {5, 11}, {6, 12}, {11, 12},
    // Legs.
    {11, 13}, {13, 15}, {12, 14}, {14, 16},
};

// Bone colors in the frame's channel order (SRGB). One per connection above.
const cv::Scalar kBoneColors[] = {
    // Face.
    cv::Scalar(255, 170, 0), cv::Scalar(255, 170, 0),
    cv::Scalar(255, 170, 0), cv::Scalar(255, 170, 0),
    // Arms.
    cv::Scalar(0, 200, 255), cv::Scalar(0, 200, 255),
    cv::Scalar(255, 100, 200), cv::Scalar(255, 100, 200),
    // Torso.
    cv::Scalar(80, 220, 60), cv::Scalar(80, 220, 60),
    cv::Scalar(80, 220, 60), cv::Scalar(80, 220, 60),
    // Legs.
    cv::Scalar(255, 80, 80), cv::Scalar(255, 80, 80),
    cv::Scalar(160, 80, 255), cv::Scalar(160, 80, 255),
};

constexpr int kNumBoneColors = sizeof(kBoneColors) / sizeof(kBoneColors[0]);
static_assert(kNumBoneColors ==
                  sizeof(kPoseConnections) / sizeof(kPoseConnections[0]),
              "Each skeleton connection needs exactly one bone color.");
constexpr int kKeypointRadius = 4;
constexpr int kBoneThickness = 2;

}  // namespace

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

    // Copy the input frame once and draw the overlay on the copy.
    auto output_frame = std::make_unique<mediapipe::ImageFrame>(
        image_frame.Format(), image_frame.Width(), image_frame.Height());

    cv::Mat src_mat = mediapipe::formats::MatView(&image_frame);
    cv::Mat dst_mat = mediapipe::formats::MatView(output_frame.get());
    src_mat.copyTo(dst_mat);

    if (!cc->Inputs().Tag("POSE_LANDMARKS").IsEmpty()) {
      const auto& pose_landmarks = cc->Inputs().Tag("POSE_LANDMARKS").Get<std::vector<mediapipe::LandmarkList>>();
      cv::Mat mat = dst_mat;
      const int width = image_frame.Width();
      const int height = image_frame.Height();

      // Draw the skeleton for each detected person: bones first, then
      // keypoints on top.
      for (const auto& landmarks : pose_landmarks) {
        const int num_landmarks = landmarks.landmark_size();

        auto point_of = [&](int idx, cv::Point* pt) -> bool {
          const auto& lm = landmarks.landmark(idx);
          if (lm.visibility() < kVisibilityThreshold) return false;
          int x = static_cast<int>(lm.x());
          int y = static_cast<int>(lm.y());
          if (x < 0 || x >= width || y < 0 || y >= height) return false;
          *pt = cv::Point(x, y);
          return true;
        };

        // Bones.
        for (int c = 0; c < kNumBoneColors; ++c) {
          const auto& conn = kPoseConnections[c];
          if (conn.first >= num_landmarks || conn.second >= num_landmarks) {
            continue;
          }
          cv::Point p1, p2;
          if (point_of(conn.first, &p1) && point_of(conn.second, &p2)) {
            cv::line(mat, p1, p2, kBoneColors[c], kBoneThickness, cv::LINE_AA);
          }
        }

        // Keypoints: filled dot with a dark outline so they read on any
        // background.
        for (int i = 0; i < num_landmarks; ++i) {
          cv::Point pt;
          if (!point_of(i, &pt)) continue;
          cv::circle(mat, pt, kKeypointRadius + 1, cv::Scalar(0, 0, 0), -1,
                     cv::LINE_AA);
          cv::circle(mat, pt, kKeypointRadius, cv::Scalar(0, 255, 0), -1,
                     cv::LINE_AA);
        }
      }
    }

    cc->Outputs().Tag("IMAGE").Add(output_frame.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(PoseRendererCalculator);

}  // namespace dsail
