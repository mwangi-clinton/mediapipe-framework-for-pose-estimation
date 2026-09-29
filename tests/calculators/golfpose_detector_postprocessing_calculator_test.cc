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

  // RTMDet output format: cls_scores [1, N, C] + bbox_preds [1, N, 4] with
  // raw ltrb distances in stride units, decoded in C++ against 2100 grid
  // priors (320x320 input, strides 8/16/32 -> 1600/400/100 priors).
  // Prior layout: index = grid_offset + row * grid + col, with cell center
  // ((col + 0.5) * stride, (row + 0.5) * stride).
  const int num_anchors = 2100;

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

    // Letterbox space is 320x320; pad_info below maps it to a 1280x720
    // original (scale 0.25, pad_y 70).

    // Candidate 0: stride-8 prior idx 732 = row 18, col 12 -> center
    // (100, 148). ltrb [8.5, 5.25, 7.5, 3.75] * 8 decodes to letterbox box
    // [32, 106, 160, 178] -> relative [0.1, 0.2, 0.5, 0.6] on the original.
    boxes_ptr[732 * 4 + 0] = 8.5f;
    boxes_ptr[732 * 4 + 1] = 5.25f;
    boxes_ptr[732 * 4 + 2] = 7.5f;
    boxes_ptr[732 * 4 + 3] = 3.75f;
    scores_ptr[732] = 0.95f;

    // Candidate 1: near duplicate of box 0 at the neighbouring prior
    // (108, 148) -> letterbox [43.2, 107.8, 164.8, 176.2], IoU > 0.65 with
    // box 0, so NMS must suppress it.
    boxes_ptr[733 * 4 + 0] = 8.1f;
    boxes_ptr[733 * 4 + 1] = 5.025f;
    boxes_ptr[733 * 4 + 2] = 7.1f;
    boxes_ptr[733 * 4 + 3] = 3.525f;
    scores_ptr[733] = 0.85f;

    // Candidate 2: stride-16 prior idx 1600 + 13*20 + 15 = 1875 -> center
    // (248, 216). ltrb [3.5, 2.375, 2.5, 1.0] * 16 decodes to letterbox box
    // [192, 178, 288, 232] -> relative [0.6, 0.6, 0.9, 0.9]. Distinct box.
    boxes_ptr[1875 * 4 + 0] = 3.5f;
    boxes_ptr[1875 * 4 + 1] = 2.375f;
    boxes_ptr[1875 * 4 + 2] = 2.5f;
    boxes_ptr[1875 * 4 + 3] = 1.0f;
    scores_ptr[1875] = 0.80f;

    // Candidate 3: below the 0.3 score threshold (must be ignored).
    boxes_ptr[734 * 4 + 0] = 1.0f;
    boxes_ptr[734 * 4 + 1] = 1.0f;
    boxes_ptr[734 * 4 + 2] = 1.0f;
    boxes_ptr[734 * 4 + 3] = 1.0f;
    scores_ptr[734] = 0.0005f;
  }

  // Padding info: 320x320 letterbox from 1280x720 original
  // scale = 0.25, pad_x = 0, pad_y = 70
  LetterboxPaddingInfo pad_info;
  pad_info.orig_width = 1280;
  pad_info.orig_height = 720;
  pad_info.target_width = 320;
  pad_info.target_height = 320;
  pad_info.scale = 0.25f;
  pad_info.pad_x = 0.0f;
  pad_info.pad_y = 70.0f;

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
  // letterbox xmin = 32.  unpad_xmin = (32 - 0) / 0.25 = 128. norm_xmin = 128 / 1280 = 0.1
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
