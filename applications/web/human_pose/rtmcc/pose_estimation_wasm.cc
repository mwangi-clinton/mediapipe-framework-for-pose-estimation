#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "mediapipe/framework/calculator_graph.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"

using namespace emscripten;

class PoseEstimator {
 public:
  PoseEstimator() = default;

  ~PoseEstimator() { Close(); }

  bool Init(const std::string& graph_config_string) {
    last_error_.clear();
    if (running_) {
      Close();
    }

    mediapipe::CalculatorGraphConfig config;
    if (!mediapipe::ParseTextProto<mediapipe::CalculatorGraphConfig>(
            graph_config_string, &config)) {
      last_error_ = "Failed to parse CalculatorGraphConfig text proto.";
      std::cerr << "[PoseEstimator] " << last_error_ << std::endl;
      return false;
    }

    // Create a fresh CalculatorGraph so models/graphs can be hot-swapped.
    graph_ = std::make_unique<mediapipe::CalculatorGraph>();

    absl::Status status = graph_->Initialize(config);
    if (!status.ok()) {
      last_error_ = "Graph Initialize failed: " + status.ToString();
      std::cerr << "[PoseEstimator] " << last_error_ << std::endl;
      graph_.reset();
      return false;
    }

    status = graph_->ObserveOutputStream(
        "pose_landmarks",
        [this](const mediapipe::Packet& packet) -> absl::Status {
          if (packet.IsEmpty()) {
            return absl::OkStatus();
          }
          const auto& landmarks =
              packet.Get<mediapipe::NormalizedLandmarkList>();
          latest_landmarks_.clear();
          latest_landmarks_.reserve(landmarks.landmark_size() * 4);
          for (const auto& landmark : landmarks.landmark()) {
            latest_landmarks_.push_back(landmark.x());
            latest_landmarks_.push_back(landmark.y());
            latest_landmarks_.push_back(landmark.z());
            latest_landmarks_.push_back(landmark.visibility());
          }
          return absl::OkStatus();
        });
    if (!status.ok()) {
      last_error_ = "ObserveOutputStream failed: " + status.ToString();
      std::cerr << "[PoseEstimator] " << last_error_ << std::endl;
      graph_.reset();
      return false;
    }

    status = graph_->StartRun({});
    if (!status.ok()) {
      last_error_ = "Graph StartRun failed: " + status.ToString();
      std::cerr << "[PoseEstimator] " << last_error_ << std::endl;
      graph_.reset();
      return false;
    }

    running_ = true;
    last_timestamp_us_ = -1;
    return true;
  }

  bool ProcessFrame(intptr_t rgba_ptr, int width, int height,
                    double timestamp_ms) {
    last_error_.clear();
    latest_landmarks_.clear();

    if (!running_) {
      last_error_ = "PoseEstimator is not initialized.";
      return false;
    }
    if (rgba_ptr == 0 || width <= 0 || height <= 0) {
      last_error_ = "Invalid frame buffer or dimensions.";
      return false;
    }

    // Copy and convert Canvas RGBA (4 ch) -> MediaPipe SRGB (3 ch) into an
    // owned ImageFrame so JS can reuse/free its staging buffer safely.
    auto image_frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, width, height,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);

    const uint8_t* src = reinterpret_cast<const uint8_t*>(rgba_ptr);
    uint8_t* dst = image_frame->MutablePixelData();
    const int dst_step = image_frame->WidthStep();

    for (int y = 0; y < height; ++y) {
      const uint8_t* src_row = src + static_cast<size_t>(y) * width * 4;
      uint8_t* dst_row = dst + static_cast<size_t>(y) * dst_step;
      for (int x = 0; x < width; ++x) {
        dst_row[x * 3 + 0] = src_row[x * 4 + 0];
        dst_row[x * 3 + 1] = src_row[x * 4 + 1];
        dst_row[x * 3 + 2] = src_row[x * 4 + 2];
      }
    }

    // MediaPipe timestamps are in microseconds and must be strictly monotonic.
    // Real microsecond spacing is required by LandmarksSmoothingCalculator's
    // One-Euro filter.
    int64_t ts_us = static_cast<int64_t>(timestamp_ms * 1000.0);
    if (ts_us <= last_timestamp_us_) {
      ts_us = last_timestamp_us_ + 1;
    }
    last_timestamp_us_ = ts_us;

    absl::Status status = graph_->AddPacketToInputStream(
        "input_video",
        mediapipe::Adopt(image_frame.release()).At(mediapipe::Timestamp(ts_us)));
    if (!status.ok()) {
      last_error_ = "AddPacketToInputStream failed: " + status.ToString();
      std::cerr << "[PoseEstimator] " << last_error_ << std::endl;
      return false;
    }

    // Under __EMSCRIPTEN__, CalculatorGraph uses the application thread, so
    // WaitUntilIdle() executes this frame synchronously on the calling thread.
    status = graph_->WaitUntilIdle();
    if (!status.ok()) {
      last_error_ = "Graph WaitUntilIdle failed: " + status.ToString();
      std::cerr << "[PoseEstimator] " << last_error_ << std::endl;
      return false;
    }

    return true;
  }

  val GetLandmarks() const { return val::array(latest_landmarks_); }

  std::string GetLastError() const { return last_error_; }

  void Close() {
    if (!running_ || !graph_) return;
    running_ = false;
    auto status = graph_->CloseInputStream("input_video");
    if (!status.ok()) {
      std::cerr << "[PoseEstimator] CloseInputStream error: "
                << status.ToString() << std::endl;
    }
    status = graph_->WaitUntilDone();
    if (!status.ok()) {
      std::cerr << "[PoseEstimator] WaitUntilDone error: "
                << status.ToString() << std::endl;
    }
    graph_.reset();
  }

 private:
  std::unique_ptr<mediapipe::CalculatorGraph> graph_;
  bool running_ = false;
  int64_t last_timestamp_us_ = -1;
  std::vector<float> latest_landmarks_;
  std::string last_error_;
};

EMSCRIPTEN_BINDINGS(pose_estimator) {
  class_<PoseEstimator>("PoseEstimator")
      .constructor<>()
      .function("Init", &PoseEstimator::Init)
      .function("ProcessFrame", &PoseEstimator::ProcessFrame)
      .function("GetLandmarks", &PoseEstimator::GetLandmarks)
      .function("GetLastError", &PoseEstimator::GetLastError)
      .function("Close", &PoseEstimator::Close);
}
