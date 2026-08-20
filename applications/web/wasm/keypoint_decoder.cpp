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
// keypoint_decoder.cpp
// ────────────────────
// Emscripten/WebAssembly build of the pose keypoint decoding math.
//
// This is a self-contained port of
//   custom/calculators/postprocessing/keypoint_utils.cc
// with the absl and OpenCV dependencies removed (neither is available to a
// plain emcc build), so the exact same DARK-UDP decoding math that runs in
// the native MediaPipe pipeline runs here inside the browser:
//
//   NHWC heatmaps (TFLite output)
//     -> transpose to NCHW        (same as KeypointDecodingCalculator)
//     -> GetMaxPreds              (argmax per heatmap)
//     -> PostDarkUdp              (gaussian blur + log + Hessian refine)
//     -> TransformPreds           (heatmap space -> image pixels, UDP)
//
// Exported C API (see web/main.js for how it is driven):
//   float* createHeatmapBuffer(int num_floats)  — input: NHWC heatmaps
//   float* createParamsBuffer(int num_floats)   — input: [cx,cy,sx,sy] * N
//   float* decodeKeypoints(int N, int K, int H, int W)
//         — runs decoding, returns pointer to N*K*3 floats (x, y, score)
//
// Build with scripts/build_web_wasm.sh.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include <emscripten/emscripten.h>

namespace {

// ── Gaussian kernel (OpenCV-compatible) ─────────────────────────────────────
// Matches cv::getGaussianKernel(ksize, 0): sigma = 0.3*((ksize-1)*0.5 - 1) + 0.8
std::vector<float> MakeGaussianKernel(int ksize) {
  const float sigma = 0.3f * ((ksize - 1) * 0.5f - 1.0f) + 0.8f;
  const int half = ksize / 2;
  std::vector<float> kernel(ksize);
  float sum = 0.0f;
  for (int i = 0; i < ksize; ++i) {
    const float x = static_cast<float>(i - half);
    kernel[i] = std::exp(-(x * x) / (2.0f * sigma * sigma));
    sum += kernel[i];
  }
  for (float& v : kernel) v /= sum;
  return kernel;
}

inline int ClampIdx(int i, int lo, int hi) {
  return i < lo ? lo : (i > hi ? hi : i);
}

// Separable Gaussian blur on one HxW slice with replicate borders.
// Equivalent to cv::GaussianBlur + cv::BORDER_REPLICATE for CV_32F data.
void GaussianBlurSlice(float* slice, int H, int W,
                       const std::vector<float>& kernel) {
  const int half = static_cast<int>(kernel.size()) / 2;
  std::vector<float> tmp(H * W);

  // Horizontal pass.
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < W; ++c) {
      float acc = 0.0f;
      for (int t = -half; t <= half; ++t) {
        acc += slice[r * W + ClampIdx(c + t, 0, W - 1)] * kernel[t + half];
      }
      tmp[r * W + c] = acc;
    }
  }
  // Vertical pass.
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < W; ++c) {
      float acc = 0.0f;
      for (int t = -half; t <= half; ++t) {
        acc += tmp[ClampIdx(r + t, 0, H - 1) * W + c] * kernel[t + half];
      }
      slice[r * W + c] = acc;
    }
  }
}

// Port of dsail::pose::GaussianBlurHeatmaps.
void GaussianBlurHeatmaps(std::vector<float>& buf, int N, int K, int H, int W,
                          int ksize) {
  const std::vector<float> kernel = MakeGaussianKernel(ksize);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      float* slice = buf.data() + (n * K + k) * H * W;
      const float origin_max = *std::max_element(slice, slice + H * W);
      if (origin_max == 0.0f) continue;

      GaussianBlurSlice(slice, H, W, kernel);

      const float new_max = *std::max_element(slice, slice + H * W);
      if (new_max > 0.0f) {
        const float scale = origin_max / new_max;
        for (int i = 0; i < H * W; ++i) slice[i] *= scale;
      }
    }
  }
}

// Port of dsail::pose::PostDarkUdp (uses replicate padding done by hand
// instead of cv::copyMakeBorder).
void PostDarkUdp(std::vector<float>& hm_buf, int N, int K, int H, int W,
                 std::vector<std::pair<float, float>>& preds, int ksize) {
  const int HW = H * W;
  GaussianBlurHeatmaps(hm_buf, N, K, H, W, ksize);

  for (float& v : hm_buf) v = std::max(v, 0.001f);
  for (float& v : hm_buf) v = std::log(v);

  const int padH = H + 2;
  const int padW = W + 2;
  std::vector<float> padded(padH * padW);

  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      const int flat = n * K + k;
      auto& pred = preds[flat];

      const float cx = pred.first + 1.0f;
      const float cy = pred.second + 1.0f;
      const int ix = static_cast<int>(cx);
      const int iy = static_cast<int>(cy);
      if (ix < 1 || ix >= padW - 1 || iy < 1 || iy >= padH - 1) continue;

      // Replicate-pad the (log) heatmap by 1 pixel on every side.
      const float* src = hm_buf.data() + flat * HW;
      for (int r = 0; r < padH; ++r) {
        const int sr = ClampIdx(r - 1, 0, H - 1);
        for (int c = 0; c < padW; ++c) {
          padded[r * padW + c] = src[sr * W + ClampIdx(c - 1, 0, W - 1)];
        }
      }
      auto p = [&](int r, int c) -> float { return padded[r * padW + c]; };

      const float i_     = p(iy, ix);
      const float ix1    = p(iy, ix + 1);
      const float iy1    = p(iy + 1, ix);
      const float ix1y1  = p(iy + 1, ix + 1);
      const float ix1_y1 = p(iy - 1, ix - 1);
      const float ix1_   = p(iy, ix - 1);
      const float iy1_   = p(iy - 1, ix);

      const float dx = 0.5f * (ix1 - ix1_);
      const float dy = 0.5f * (iy1 - iy1_);

      const float dxx = ix1 - 2.0f * i_ + ix1_;
      const float dyy = iy1 - 2.0f * i_ + iy1_;
      const float dxy = 0.5f * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ +
                                ix1_y1);

      const float det = dxx * dyy - dxy * dxy;
      constexpr float kEps = 1.1920929e-07f;  // float epsilon
      if (std::abs(det) < kEps) continue;
      const float inv_det = 1.0f / (det + kEps);

      pred.first  -= (dyy * dx - dxy * dy) * inv_det;
      pred.second -= (-dxy * dx + dxx * dy) * inv_det;
    }
  }
}

// Port of dsail::pose::TransformPreds (UDP variant).
void TransformPredsUdp(std::pair<float, float>* coords, int K,
                       float center_x, float center_y,
                       float scale_x, float scale_y,
                       int hm_w, int hm_h) {
  const float sw = scale_x * 200.0f;
  const float sh = scale_y * 200.0f;
  const float sx = sw / (static_cast<float>(hm_w) - 1.0f);
  const float sy = sh / (static_cast<float>(hm_h) - 1.0f);
  for (int k = 0; k < K; ++k) {
    coords[k].first  = coords[k].first * sx + center_x - sw * 0.5f;
    coords[k].second = coords[k].second * sy + center_y - sh * 0.5f;
  }
}

// ── Module state (single-buffer, single-threaded — the JS side is the only
// caller and drives it synchronously, one frame at a time). ─────────────────
float* g_heatmap_buf = nullptr;   // NHWC input, N*H*W*K floats
size_t g_heatmap_cap = 0;
float* g_params_buf = nullptr;    // [cx, cy, sx, sy] per person
size_t g_params_cap = 0;
std::vector<float> g_output;      // N*K*3: (x, y, score) per keypoint

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
float* createHeatmapBuffer(int num_floats) {
  if (static_cast<size_t>(num_floats) > g_heatmap_cap) {
    std::free(g_heatmap_buf);
    g_heatmap_buf = static_cast<float*>(
        std::malloc(static_cast<size_t>(num_floats) * sizeof(float)));
    g_heatmap_cap = static_cast<size_t>(num_floats);
  }
  return g_heatmap_buf;
}

EMSCRIPTEN_KEEPALIVE
float* createParamsBuffer(int num_floats) {
  if (static_cast<size_t>(num_floats) > g_params_cap) {
    std::free(g_params_buf);
    g_params_buf = static_cast<float*>(
        std::malloc(static_cast<size_t>(num_floats) * sizeof(float)));
    g_params_cap = static_cast<size_t>(num_floats);
  }
  return g_params_buf;
}

// Decodes keypoints from the heatmap + params buffers.
// Heatmap input is NHWC exactly as TFLite produces it: [N, H, W, K].
// Params: per person {cx, cy, sx, sy} — pixel center and (w/200, h/200) scale,
// same convention as UDPPreprocessingCalculator.
// Returns pointer to N*K*3 floats: (x, y, score) per keypoint, image pixels.
EMSCRIPTEN_KEEPALIVE
float* decodeKeypoints(int N, int K, int H, int W) {
  const int HW = H * W;
  const int total = N * K * HW;

  // NHWC -> NCHW transpose (same as KeypointDecodingCalculator::Process).
  std::vector<float> nchw(total);
  for (int n = 0; n < N; ++n) {
    for (int h = 0; h < H; ++h) {
      for (int w = 0; w < W; ++w) {
        for (int k = 0; k < K; ++k) {
          nchw[((n * K + k) * H + h) * W + w] =
              g_heatmap_buf[((n * H + h) * W + w) * K + k];
        }
      }
    }
  }

  // GetMaxPreds.
  std::vector<std::pair<float, float>> preds(N * K);
  std::vector<float> maxvals(N * K);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      const float* slice = nchw.data() + (n * K + k) * HW;
      const float* max_ptr = std::max_element(slice, slice + HW);
      const float maxval = *max_ptr;
      const int idx = static_cast<int>(max_ptr - slice);
      const int flat = n * K + k;
      if (maxval > 0.0f) {
        preds[flat] = {static_cast<float>(idx % W),
                       static_cast<float>(idx / W)};
      } else {
        preds[flat] = {-1.0f, -1.0f};
      }
      maxvals[flat] = maxval;
    }
  }

  // DARK-UDP refinement (use_udp=true, post_process="default", kernel=11 —
  // the same defaults as the desktop graph).
  PostDarkUdp(nchw, N, K, H, W, preds, /*ksize=*/11);

  // Back to image coordinates.
  g_output.resize(static_cast<size_t>(N) * K * 3);
  for (int n = 0; n < N; ++n) {
    const float cx = g_params_buf[n * 4 + 0];
    const float cy = g_params_buf[n * 4 + 1];
    const float sx = g_params_buf[n * 4 + 2];
    const float sy = g_params_buf[n * 4 + 3];
    TransformPredsUdp(preds.data() + n * K, K, cx, cy, sx, sy, W, H);
    for (int k = 0; k < K; ++k) {
      g_output[(n * K + k) * 3 + 0] = preds[n * K + k].first;
      g_output[(n * K + k) * 3 + 1] = preds[n * K + k].second;
      g_output[(n * K + k) * 3 + 2] = maxvals[n * K + k];
    }
  }
  return g_output.data();
}

}  // extern "C"
