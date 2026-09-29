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

// Golf club 5-keypoint connections: grip(0) -> shaft(1) -> hosel(2) -> heel(3) -> toe(4).
constexpr std::pair<int, int> kClubConnections[] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 4},
};
constexpr int kNumClubConnections = sizeof(kClubConnections) / sizeof(kClubConnections[0]);
const cv::Scalar kClubBoneColor(0, 240, 255);     // Bright yellow-cyan
const cv::Scalar kClubKeypointColor(0, 255, 255); // Cyan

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
    if (cc->Inputs().HasTag("NORM_LANDMARKS")) {
      cc->Inputs().Tag("NORM_LANDMARKS").Set<std::vector<mediapipe::NormalizedLandmarkList>>();
    }
    if (cc->Inputs().HasTag("POSE_LANDMARKS")) {
      cc->Inputs().Tag("POSE_LANDMARKS").Set<std::vector<mediapipe::LandmarkList>>();
    }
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

    const int width = image_frame.Width();
    const int height = image_frame.Height();

    auto draw_skeleton = [&](int num_landmarks, auto point_of) {
      if (num_landmarks == 5) {
        // Golf club (5 keypoints)
        for (int c = 0; c < kNumClubConnections; ++c) {
          const auto& conn = kClubConnections[c];
          if (conn.first >= num_landmarks || conn.second >= num_landmarks) continue;
          cv::Point p1, p2;
          if (point_of(conn.first, &p1) && point_of(conn.second, &p2)) {
            cv::line(dst_mat, p1, p2, kClubBoneColor, kBoneThickness + 1, cv::LINE_AA);
          }
        }
        for (int i = 0; i < num_landmarks; ++i) {
          cv::Point pt;
          if (!point_of(i, &pt)) continue;
          cv::circle(dst_mat, pt, kKeypointRadius + 2, cv::Scalar(0, 0, 0), -1, cv::LINE_AA);
          cv::circle(dst_mat, pt, kKeypointRadius + 1, kClubKeypointColor, -1, cv::LINE_AA);
        }
      } else {
        // Human pose (17 keypoints)
        for (int c = 0; c < kNumBoneColors; ++c) {
          const auto& conn = kPoseConnections[c];
          if (conn.first >= num_landmarks || conn.second >= num_landmarks) continue;
          cv::Point p1, p2;
          if (point_of(conn.first, &p1) && point_of(conn.second, &p2)) {
            cv::line(dst_mat, p1, p2, kBoneColors[c], kBoneThickness, cv::LINE_AA);
          }
        }
        for (int i = 0; i < num_landmarks; ++i) {
          cv::Point pt;
          if (!point_of(i, &pt)) continue;
          cv::circle(dst_mat, pt, kKeypointRadius + 1, cv::Scalar(0, 0, 0), -1, cv::LINE_AA);
          cv::circle(dst_mat, pt, kKeypointRadius, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
        }
      }
    };

    // Render unnormalized landmarks if present.
    if (cc->Inputs().HasTag("POSE_LANDMARKS") &&
        !cc->Inputs().Tag("POSE_LANDMARKS").IsEmpty()) {
      const auto& pose_landmarks =
          cc->Inputs().Tag("POSE_LANDMARKS").Get<std::vector<mediapipe::LandmarkList>>();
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
        draw_skeleton(num_landmarks, point_of);
      }
    }

    // Render normalized landmarks if present.
    if (cc->Inputs().HasTag("NORM_LANDMARKS") &&
        !cc->Inputs().Tag("NORM_LANDMARKS").IsEmpty()) {
      const auto& norm_landmarks =
          cc->Inputs().Tag("NORM_LANDMARKS").Get<std::vector<mediapipe::NormalizedLandmarkList>>();
      for (const auto& landmarks : norm_landmarks) {
        const int num_landmarks = landmarks.landmark_size();
        auto point_of = [&](int idx, cv::Point* pt) -> bool {
          const auto& lm = landmarks.landmark(idx);
          if (lm.visibility() < kVisibilityThreshold) return false;
          int x = static_cast<int>(lm.x() * width);
          int y = static_cast<int>(lm.y() * height);
          if (x < 0 || x >= width || y < 0 || y >= height) return false;
          *pt = cv::Point(x, y);
          return true;
        };
        draw_skeleton(num_landmarks, point_of);
      }
    }

    cc->Outputs().Tag("IMAGE").Add(output_frame.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(PoseRendererCalculator);

}  // namespace dsail
