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
//
// keypoint_utils.h
// ─────────────────
// Pure C++ utility functions for decoding pose keypoints from heatmaps.
//
// These are direct ports of the Python functions used during training:
//   _get_max_preds        → GetMaxPreds
//   _gaussian_blur        → GaussianBlurHeatmaps
//   _taylor               → Taylor
//   post_dark_udp         → PostDarkUdp
//   transform_preds       → TransformPreds
//   keypoints_from_heatmaps → KeypointsFromHeatmaps
//
// Heatmap convention (after transposition from TFLite NHWC output):
//   heatmaps: [N, K, H, W]   (N persons, K keypoints, H height, W width)
//   centers:  [N, 2]          (x_c, y_c) in pixel coordinates
//   scales:   [N, 2]          (w/200, h/200)
//
// The TFLite model outputs [N, H=64, W=48, K=17] NHWC.
// Callers must transpose to [N, K=17, H=64, W=48] before calling these utils.

#ifndef CUSTOM_CALCULATORS_POSTPROCESSING_KEYPOINT_UTILS_H_
#define CUSTOM_CALCULATORS_POSTPROCESSING_KEYPOINT_UTILS_H_

#include <array>
#include <string>
#include <vector>

#include "absl/status/statusor.h"

namespace dsail {
namespace pose {

// ── Types ──────────────────────────────────────────────────────────────────

// A single keypoint prediction: pixel (x, y) in the original image + score.
struct Keypoint {
  float x;
  float y;
  float score;  // = maxval from heatmap
};

// Predictions for one person: K keypoints.
using PersonKeypoints = std::vector<Keypoint>;

// Batch result: N persons.
using BatchKeypoints = std::vector<PersonKeypoints>;

// Heatmap data stored as a flat row-major float buffer.
// Shape: [N, K, H, W]  — caller must own the memory.
struct Heatmaps {
  const float* data;  // pointer to float data, NOT owned
  int N;              // batch / persons
  int K;              // keypoints
  int H;              // heatmap height
  int W;              // heatmap width

  // Accessor: heatmaps[n][k][h][w]
  float at(int n, int k, int h, int w) const {
    return data[((n * K + k) * H + h) * W + w];
  }

  // Mutable accessor for in-place operations.
  float& at_mut(std::vector<float>& buf, int n, int k, int h, int w) const {
    return buf[((n * K + k) * H + h) * W + w];
  }

  int total() const { return N * K * H * W; }
};

// ── Core decoding functions ─────────────────────────────────────────────────

// GetMaxPreds
// -----------
// Find the (x, y) location of the maximum value in each [H×W] heatmap.
//
// Args:
//   heatmaps  – [N, K, H, W] heatmap buffer.
//   out_preds – Output [N, K, 2] predicted (x, y) locations (float).
//   out_vals  – Output [N, K] max confidence values.
//
// Returns absl::OkStatus() on success.
absl::Status GetMaxPreds(const Heatmaps& heatmaps,
                         std::vector<std::array<float, 2>>& out_preds,
                         std::vector<float>& out_vals);

// GaussianBlurHeatmaps
// --------------------
// Apply a Gaussian blur independently to each [H×W] heatmap slice.
// Modulates the heatmap distribution in-place.
//
// Args:
//   buf     – Mutable flat buffer [N*K*H*W].
//   hm      – Shape descriptor for the buffer.
//   kernel  – Gaussian kernel size (must be odd). K=11 for sigma≈2.
void GaussianBlurHeatmaps(std::vector<float>& buf, const Heatmaps& hm,
                          int kernel);

// Taylor
// ------
// Distribution-aware 2nd-order Taylor-expansion coordinate refinement.
// Ref: Zhang et al. "Distribution-Aware Coordinate Representation for
//      Human Pose Estimation" (CVPR 2020).
//
// Args:
//   hm    – Single [H×W] heatmap (row-major).
//   H, W  – Dimensions.
//   coord – [x, y] predicted location; updated in-place.
void Taylor(const float* hm, int H, int W, std::array<float, 2>& coord);

// PostDarkUdp
// -----------
// DARK post-processing for UDP (Unbiased Data Processing).
// Ref: Huang et al. "The Devil is in the Details" (CVPR 2020).
//
// Applies Gaussian blur to each heatmap slice, then uses the Hessian of the
// log-heatmap to refine coordinate predictions.
//
// Args:
//   hm_buf  – Mutable copy of heatmaps [N*K*H*W]; modified in-place.
//   hm_desc – Shape descriptor.
//   preds   – [N*K, 2] predicted (x, y) to be refined in-place.
//   kernel  – Gaussian kernel size (odd).
void PostDarkUdp(std::vector<float>& hm_buf, const Heatmaps& hm_desc,
                 std::vector<std::array<float, 2>>& preds, int kernel);

// TransformPreds
// --------------
// Map heatmap-space coordinates back to original image pixel space.
//
// Args:
//   coords      – [K, 2] heatmap-space (x, y); modified in-place.
//   center      – Bounding-box centre (x_c, y_c) in image pixels.
//   scale       – (w/200, h/200).
//   output_size – {W_hm, H_hm}  (heatmap width, heatmap height).
//   use_udp     – If true use UDP formula (denominator = size-1).
void TransformPreds(std::vector<std::array<float, 2>>& coords,
                    std::array<float, 2> center, std::array<float, 2> scale,
                    std::array<int, 2> output_size, bool use_udp);

// ── Main entry point ────────────────────────────────────────────────────────

// KeypointsFromHeatmaps
// ---------------------
// Full decoding pipeline: heatmaps → image-space keypoints.
//
// Mirrors keypoints_from_heatmaps() from the Python training code exactly.
//
// Args:
//   heatmaps   – [N, K, H, W] heatmap buffer (NCHW, already transposed).
//   centers    – [N] centre coordinates {x_c, y_c}.
//   scales     – [N] scale values {w/200, h/200}.
//   use_udp    – Enable UDP (Unbiased Data Processing). Default: true.
//   post_process – "default", "unbiased", "megvii", or "" (none).
//   kernel     – Gaussian kernel size for blur/modulation. Default: 11.
//   target_type – "GaussianHeatmap" or "CombinedTarget". Default: GaussianHeatmap.
//
// Returns:
//   BatchKeypoints — one PersonKeypoints per person in the batch.
absl::StatusOr<BatchKeypoints> KeypointsFromHeatmaps(
    const Heatmaps& heatmaps,
    const std::vector<std::array<float, 2>>& centers,
    const std::vector<std::array<float, 2>>& scales,
    bool use_udp = true,
    const std::string& post_process = "default",
    int kernel = 11,
    const std::string& target_type = "GaussianHeatmap");

}  // namespace pose
}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_POSTPROCESSING_KEYPOINT_UTILS_H_
