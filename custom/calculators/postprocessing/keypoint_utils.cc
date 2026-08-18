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

#include "custom/calculators/postprocessing/keypoint_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"

namespace dsail {
namespace pose {

absl::Status GetMaxPreds(const Heatmaps& hm,
                         std::vector<std::array<float, 2>>& out_preds,
                         std::vector<float>& out_vals) {
  const int N = hm.N;
  const int K = hm.K;
  const int H = hm.H;
  const int W = hm.W;
  const int HW = H * W;

  out_preds.resize(N * K);
  out_vals.resize(N * K);

  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      const float* slice = hm.data + (n * K + k) * HW;

      // argmax over the flattened H×W slice
      const float* max_ptr = std::max_element(slice, slice + HW);
      float maxval = *max_ptr;
      int idx = static_cast<int>(max_ptr - slice);

      int px = idx % W;
      int py = idx / W;

      int flat = n * K + k;
      if (maxval > 0.0f) {
        out_preds[flat] = {static_cast<float>(px), static_cast<float>(py)};
      } else {
        out_preds[flat] = {-1.0f, -1.0f};
      }
      out_vals[flat] = maxval;
    }
  }
  return absl::OkStatus();
}

void GaussianBlurHeatmaps(std::vector<float>& buf, const Heatmaps& hm,
                           int kernel) {
  const int N = hm.N;
  const int K = hm.K;
  const int H = hm.H;
  const int W = hm.W;
  const int border = (kernel - 1) / 2;
  const int padH = H + 2 * border;
  const int padW = W + 2 * border;

  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      float* slice = buf.data() + (n * K + k) * H * W;

      float origin_max = *std::max_element(slice, slice + H * W);
      if (origin_max == 0.0f) continue;

      cv::Mat src(H, W, CV_32F, slice);
      cv::Mat padded;
      cv::copyMakeBorder(src, padded, border, border, border, border,
                         cv::BORDER_REPLICATE);
      cv::GaussianBlur(padded, padded, cv::Size(kernel, kernel), 0);

      cv::Mat dst_view(H, W, CV_32F, slice);
      padded(cv::Rect(border, border, W, H)).copyTo(dst_view);

      float new_max = *std::max_element(slice, slice + H * W);
      if (new_max > 0.0f) {
        float scale = origin_max / new_max;
        for (int i = 0; i < H * W; ++i) slice[i] *= scale;
      }
    }
  }
}

void Taylor(const float* hm, int H, int W, std::array<float, 2>& coord) {
  int px = static_cast<int>(coord[0]);
  int py = static_cast<int>(coord[1]);

  if (px <= 1 || px >= W - 2 || py <= 1 || py >= H - 2) return;

  auto v = [&](int r, int c) -> float { return hm[r * W + c]; };

  float dx  = 0.5f * (v(py, px + 1) - v(py, px - 1));
  float dy  = 0.5f * (v(py + 1, px) - v(py - 1, px));
  float dxx = 0.25f * (v(py, px + 2) - 2.0f * v(py, px) + v(py, px - 2));
  float dyy = 0.25f * (v(py + 2, px) - 2.0f * v(py, px) + v(py - 2, px));
  float dxy = 0.25f * (v(py + 1, px + 1) - v(py - 1, px + 1) -
                        v(py + 1, px - 1) + v(py - 1, px - 1));

  float det = dxx * dyy - dxy * dxy;
  if (std::abs(det) < 1e-10f) return;

  // Hessian inverse × gradient (2×2 closed-form)
  float inv_det = 1.0f / det;
  float offset_x = -(dyy * dx - dxy * dy) * inv_det;
  float offset_y = -(-dxy * dx + dxx * dy) * inv_det;

  coord[0] += offset_x;
  coord[1] += offset_y;
}

void PostDarkUdp(std::vector<float>& hm_buf, const Heatmaps& hm_desc,
                 std::vector<std::array<float, 2>>& preds, int kernel) {
  const int N = hm_desc.N;
  const int K = hm_desc.K;
  const int H = hm_desc.H;
  const int W = hm_desc.W;
  const int HW = H * W;

  GaussianBlurHeatmaps(hm_buf, hm_desc, kernel);

  for (float& v : hm_buf) v = std::max(v, 0.001f);

  for (float& v : hm_buf) v = std::log(v);

  const int padH = H + 2;
  const int padW = W + 2;

  auto build_padded = [&](int n, int k) -> std::vector<float> {
    std::vector<float> padded(padH * padW);
    const float* src = hm_buf.data() + (n * K + k) * HW;
    cv::Mat src_mat(H, W, CV_32F, const_cast<float*>(src));
    cv::Mat pad_mat(padH, padW, CV_32F, padded.data());
    cv::copyMakeBorder(src_mat, pad_mat, 1, 1, 1, 1, cv::BORDER_REPLICATE);
    return padded;
  };

  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      int flat = n * K + k;
      auto& pred = preds[flat];

      float cx = pred[0] + 1.0f; 
      float cy = pred[1] + 1.0f;
      int ix = static_cast<int>(cx);
      int iy = static_cast<int>(cy);

      if (ix < 1 || ix >= padW - 1 || iy < 1 || iy >= padH - 1) continue;

      std::vector<float> padded = build_padded(n, k);
      auto p = [&](int r, int c) -> float { return padded[r * padW + c]; };

      float i_   = p(iy, ix);
      float ix1  = p(iy, ix + 1);
      float iy1  = p(iy + 1, ix);
      float ix1y1  = p(iy + 1, ix + 1);
      float ix1_y1_ = p(iy - 1, ix - 1);
      float ix1_   = p(iy, ix - 1);
      float iy1_   = p(iy - 1, ix);

      float dx = 0.5f * (ix1 - ix1_);
      float dy = 0.5f * (iy1 - iy1_);

      float dxx = ix1 - 2.0f * i_ + ix1_;
      float dyy = iy1 - 2.0f * i_ + iy1_;
      float dxy = 0.5f * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_);

      float det = dxx * dyy - dxy * dxy;
      constexpr float kEps = std::numeric_limits<float>::epsilon();
      if (std::abs(det) < kEps) continue;
      float inv_det = 1.0f / (det + kEps);

      pred[0] -= (dyy * dx - dxy * dy) * inv_det;
      pred[1] -= (-dxy * dx + dxx * dy) * inv_det;
    }
  }
}

void TransformPreds(std::vector<std::array<float, 2>>& coords,
                    std::array<float, 2> center, std::array<float, 2> scale,
                    std::array<int, 2> output_size, bool use_udp) {
  float sw = scale[0] * 200.0f;
  float sh = scale[1] * 200.0f;

  float scale_x, scale_y;
  if (use_udp) {
    scale_x = sw / (static_cast<float>(output_size[0]) - 1.0f);
    scale_y = sh / (static_cast<float>(output_size[1]) - 1.0f);
  } else {
    scale_x = sw / static_cast<float>(output_size[0]);
    scale_y = sh / static_cast<float>(output_size[1]);
  }

  for (auto& c : coords) {
    c[0] = c[0] * scale_x + center[0] - sw * 0.5f;
    c[1] = c[1] * scale_y + center[1] - sh * 0.5f;
  }
}

absl::StatusOr<BatchKeypoints> KeypointsFromHeatmaps(
    const Heatmaps& heatmaps,
    const std::vector<std::array<float, 2>>& centers,
    const std::vector<std::array<float, 2>>& scales,
    bool use_udp,
    const std::string& post_process,
    int kernel,
    const std::string& target_type) {
  const int N = heatmaps.N;
  const int K = heatmaps.K;
  const int H = heatmaps.H;
  const int W = heatmaps.W;

  if (static_cast<int>(centers.size()) != N ||
      static_cast<int>(scales.size()) != N) {
    return absl::InvalidArgumentError(absl::StrCat(
        "centers/scales size (", centers.size(), ") must match batch size N=", N));
  }
  if (use_udp && post_process == "megvii") {
    return absl::InvalidArgumentError(
        "use_udp and post_process='megvii' are mutually exclusive");
  }

  ABSL_LOG(INFO) << "KeypointsFromHeatmaps: N=" << N << " K=" << K
                 << " H=" << H << " W=" << W
                 << " use_udp=" << use_udp
                 << " post_process=" << post_process;

  std::vector<float> hm_buf(heatmaps.data,
                             heatmaps.data + heatmaps.total());
  Heatmaps hm_mut{hm_buf.data(), N, K, H, W};
  if (post_process == "megvii") {
    GaussianBlurHeatmaps(hm_buf, hm_mut, kernel);
  }
  std::vector<std::array<float, 2>> preds;
  std::vector<float> maxvals;

  if (use_udp) {
    if (target_type != "GaussianHeatmap" && target_type != "gaussianheatmap") {
      return absl::UnimplementedError(
          "CombinedTarget is not yet implemented in C++. Use GaussianHeatmap.");
    }
    absl::Status status = GetMaxPreds(hm_mut, preds, maxvals);
    if (!status.ok()) return status;
    PostDarkUdp(hm_buf, hm_mut, preds, kernel);
  } else {
    absl::Status status = GetMaxPreds(hm_mut, preds, maxvals);
    if (!status.ok()) return status;

    if (post_process == "unbiased") {
      // Log-space modulation + Taylor refinement
      GaussianBlurHeatmaps(hm_buf, hm_mut, kernel);
      for (float& v : hm_buf) v = std::log(std::max(v, 1e-10f));
      for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
          int flat = n * K + k;
          const float* slice = hm_buf.data() + flat * H * W;
          Taylor(slice, H, W, preds[flat]);
        }
      }
    } else if (!post_process.empty() && post_process != "none") {
      // Default: +/-0.25 shift
      for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
          int flat = n * K + k;
          const float* slice = hm_buf.data() + flat * H * W;
          int px = static_cast<int>(preds[flat][0]);
          int py = static_cast<int>(preds[flat][1]);
          if (px > 1 && px < W - 1 && py > 1 && py < H - 1) {
            float dx = slice[py * W + px + 1] - slice[py * W + px - 1];
            float dy = slice[(py + 1) * W + px] - slice[(py - 1) * W + px];
            preds[flat][0] += (dx > 0.0f ? 0.25f : -0.25f);
            preds[flat][1] += (dy > 0.0f ? 0.25f : -0.25f);
            if (post_process == "megvii") {
              preds[flat][0] += 0.5f;
              preds[flat][1] += 0.5f;
            }
          }
        }
      }
    }
  }

  BatchKeypoints result(N);
  for (int n = 0; n < N; ++n) {
    std::vector<std::array<float, 2>> person_coords(K);
    for (int k = 0; k < K; ++k) {
      person_coords[k] = preds[n * K + k];
    }

    TransformPreds(person_coords, centers[n], scales[n], {W, H}, use_udp);

    result[n].resize(K);
    for (int k = 0; k < K; ++k) {
      float score = maxvals[n * K + k];
      if (post_process == "megvii") score = score / 255.0f + 0.5f;
      result[n][k] = {person_coords[k][0], person_coords[k][1], score};
    }
  }

  ABSL_LOG(INFO) << "Decoded keypoints for " << N << " person(s).";
  return result;
}

}  
}  
