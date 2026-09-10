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

#include "custom/calculators/golfpose/letterbox_padding_info.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "mediapipe/framework/calculator_runner.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include "mediapipe/framework/formats/tensor.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/port/status_matchers.h"

namespace dsail {
namespace {

TEST(GolfPoseDetectorPostprocessingCalculatorTest, NMSAndUnpadding) {
  mediapipe::CalculatorRunner runner(R"(
    calculator: "GolfPoseDetectorPostprocessingCalculator"
    input_stream: "TENSORS:tensors"
    input_stream: "PAD_INFO:pad_info"
    output_stream: "DETECTIONS:detections"
    output_stream: "NORM_RECTS:crop_rects"
  )");

  const int num_anchors = 8400;

  // Create mock boxes [1, 8400, 4] and scores [1, 8400, 1]
  auto tensors = std::make_unique<std::vector<mediapipe::Tensor>>();
  tensors->emplace_back(mediapipe::Tensor::ElementType::kFloat32,
                        mediapipe::Tensor::Shape({1, num_anchors, 4}));
  tensors->emplace_back(mediapipe::Tensor::ElementType::kFloat32,
                        mediapipe::Tensor::Shape({1, num_anchors, 1}));

  {
    auto boxes_view = (*tensors)[0].GetCpuWriteView();
    auto scores_view = (*tensors)[1].GetCpuWriteView();
    float* boxes_ptr = boxes_view.buffer<float>();
    float* scores_ptr = scores_view.buffer<float>();

    std::fill(boxes_ptr, boxes_ptr + num_anchors * 4, 0.0f);
    std::fill(scores_ptr, scores_ptr + num_anchors, 0.0f);

    // Set candidate 0: High confidence box at [0.1, 0.2, 0.5, 0.6] in 640x640 net coords
    boxes_ptr[0] = 0.1f;
    boxes_ptr[1] = 0.2f;
    boxes_ptr[2] = 0.5f;
    boxes_ptr[3] = 0.6f;
    scores_ptr[0] = 0.95f;

    // Set candidate 1: Near duplicate of box 0 with high IoU (should be suppressed by NMS)
    boxes_ptr[4] = 0.11f;
    boxes_ptr[5] = 0.21f;
    boxes_ptr[6] = 0.49f;
    boxes_ptr[7] = 0.59f;
    scores_ptr[1] = 0.85f;

    // Set candidate 2: Distinct box at [0.6, 0.6, 0.9, 0.9]
    boxes_ptr[8] = 0.6f;
    boxes_ptr[9] = 0.6f;
    boxes_ptr[10] = 0.9f;
    boxes_ptr[11] = 0.9f;
    scores_ptr[2] = 0.80f;

    // Set candidate 3: Low confidence box below 0.001 threshold (should be ignored)
    boxes_ptr[12] = 0.3f;
    boxes_ptr[13] = 0.3f;
    boxes_ptr[14] = 0.4f;
    boxes_ptr[15] = 0.4f;
    scores_ptr[3] = 0.0005f;
  }

  // Padding info: 640x640 input from 1280x720 original
  // scale = 0.5, pad_x = 0, pad_y = 140
  LetterboxPaddingInfo pad_info;
  pad_info.orig_width = 1280;
  pad_info.orig_height = 720;
  pad_info.target_width = 640;
  pad_info.target_height = 640;
  pad_info.scale = 0.5f;
  pad_info.pad_x = 0.0f;
  pad_info.pad_y = 140.0f;

  runner.MutableInputs()->Tag("TENSORS").packets.push_back(
      mediapipe::Adopt(tensors.release()).At(mediapipe::Timestamp(1)));
  runner.MutableInputs()->Tag("PAD_INFO").packets.push_back(
      mediapipe::MakePacket<LetterboxPaddingInfo>(pad_info).At(mediapipe::Timestamp(1)));

  MP_ASSERT_OK(runner.Run());

  const auto& det_pkts = runner.Outputs().Tag("DETECTIONS").packets;
  ASSERT_EQ(det_pkts.size(), 1);
  const auto& detections = det_pkts[0].Get<std::vector<mediapipe::Detection>>();

  // Duplicate box 1 suppressed by NMS; box 3 suppressed by score threshold
  // Expect exactly 2 detections (box 0 and box 2)
  ASSERT_EQ(detections.size(), 2);

  EXPECT_EQ(detections[0].label(0), "golfer");
  EXPECT_NEAR(detections[0].score(0), 0.95f, 1e-4f);

  // Check unpadded coordinates for box 0:
  // net_xmin = 0.1 * 640 = 64.  unpad_xmin = (64 - 0) / 0.5 = 128. norm_xmin = 128 / 1280 = 0.1
  const auto& bb0 = detections[0].location_data().relative_bounding_box();
  EXPECT_NEAR(bb0.xmin(), 0.1f, 1e-3f);

  // Verify NORM_RECTS output
  const auto& rect_pkts = runner.Outputs().Tag("NORM_RECTS").packets;
  ASSERT_EQ(rect_pkts.size(), 1);
  const auto& rects = rect_pkts[0].Get<std::vector<mediapipe::NormalizedRect>>();
  ASSERT_EQ(rects.size(), 2);
  EXPECT_NEAR(rects[0].width(), bb0.width(), 1e-4f);
  EXPECT_NEAR(rects[0].height(), bb0.height(), 1e-4f);
}

}  // namespace
}  // namespace dsail
