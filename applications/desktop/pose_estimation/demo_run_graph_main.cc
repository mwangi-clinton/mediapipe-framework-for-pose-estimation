// Copyright 2019 The MediaPipe Authors.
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
// Desktop runner for MediaPipe pose estimation graphs (webcam, video, stdin).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/absl_log.h"
#include "mediapipe/calculators/tensor/inference_calculator_utils.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/opencv_highgui_inc.h"
#include "mediapipe/framework/port/opencv_imgcodecs_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/opencv_video_inc.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"
#include "mediapipe/util/resource_util.h"

constexpr char kInputStream[] = "input_video";
constexpr char kOutputStream[] = "output_video";
constexpr char kWindowName[] = "MediaPipe";
constexpr char kLandmarksStream[] = "pose_landmarks";

ABSL_FLAG(std::string, calculator_graph_config_file, "",
          "Name of file containing text format CalculatorGraphConfig proto.");
ABSL_FLAG(std::string, input_video_path, "",
          "Full path of video to load. "
          "If not provided, attempt to use a webcam.");
ABSL_FLAG(std::string, output_video_path, "",
          "Full path of where to save result (.mp4 only). "
          "If not provided, show result in a window.");
ABSL_FLAG(int, camera_id, 0,
          "ID of the webcam to use (default is 0).");
ABSL_FLAG(int, target_fps, 60,
          "Target webcam capture FPS (default 60; requests MJPG when > 30).");
ABSL_FLAG(bool, show_fps, true,
          "Overlay live smoothed FPS onto the displayed/saved output frame.");
ABSL_FLAG(bool, headless, false,
          "Disable GUI window display (useful for headless video benchmarks).");
ABSL_FLAG(bool, enable_landmark_json_log, false,
          "Log per-frame LANDMARKS_JSON payloads to stderr.");

namespace {

// Chooses a machine-appropriate XNNPACK worker count when the user has not
// explicitly set --xnnpack_default_num_threads. Using half of logical CPUs
// (clamped to [1, 4]) matches physical core counts on typical SMT laptops and
// avoids thread-pool synchronization overhead on lightweight pose CNNs while
// leaving cores free for camera capture, OpenCV, and display.
void ConfigureAutoXnnpackThreads() {
  if (absl::GetFlag(FLAGS_xnnpack_default_num_threads) > 0) {
    ABSL_LOG(INFO) << "Using user-specified XNNPACK threads: "
                   << absl::GetFlag(FLAGS_xnnpack_default_num_threads);
    return;
  }
  const unsigned int hw_threads = std::thread::hardware_concurrency();
  const int auto_threads =
      hw_threads > 0 ? std::clamp(static_cast<int>(hw_threads / 2), 1, 4) : 4;
  absl::SetFlag(&FLAGS_xnnpack_default_num_threads, auto_threads);
  ABSL_LOG(INFO) << "Auto-configured XNNPACK threads: " << auto_threads
                 << " (logical CPUs=" << hw_threads << ")";
}

// Disables UVC V4L2_CID_EXPOSURE_AUTO_PRIORITY (default 1 on Linux laptops),
// which otherwise drops webcam hardware framerate from 30 FPS down to ~10 FPS
// in indoor/evening lighting. Best-effort and non-fatal if unsupported.
void DisableV4L2DynamicFramerate(int camera_id) {
#ifdef __linux__
  const std::string dev = "/dev/video" + std::to_string(camera_id);
  const int fd = open(dev.c_str(), O_RDWR);
  if (fd < 0) return;
  struct v4l2_control ctrl {};
  ctrl.id = V4L2_CID_EXPOSURE_AUTO_PRIORITY;
  if (ioctl(fd, VIDIOC_G_CTRL, &ctrl) == 0 && ctrl.value != 0) {
    ctrl.value = 0;
    if (ioctl(fd, VIDIOC_S_CTRL, &ctrl) == 0) {
      ABSL_LOG(INFO) << "Disabled V4L2_CID_EXPOSURE_AUTO_PRIORITY on " << dev
                     << " to prevent low-light 10 FPS camera throttling.";
    }
  }
  close(fd);
#else
  (void)camera_id;
#endif
}

// Asynchronous latest-frame webcam reader so V4L2 grab latency does not stall
// the inference/display loop.
class AsyncWebcamGrabber {
 public:
  explicit AsyncWebcamGrabber(cv::VideoCapture* capture) : capture_(capture) {}
  ~AsyncWebcamGrabber() { Stop(); }

  void Start() {
    running_.store(true);
    worker_ = std::thread([this]() {
      cv::Mat raw;
      int empty_count = 0;
      while (running_.load()) {
        if (!capture_->read(raw) || raw.empty()) {
          empty_count++;
          if (empty_count > 100) {
            std::lock_guard<std::mutex> lock(mu_);
            failed_ = true;
            cv_.notify_all();
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          continue;
        }
        empty_count = 0;
        {
          std::lock_guard<std::mutex> lock(mu_);
          raw.copyTo(latest_frame_);
          has_frame_ = true;
        }
        cv_.notify_one();
      }
    });
  }

  bool PopLatest(cv::Mat* out) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this]() {
      return has_frame_ || failed_ || !running_.load();
    });
    if (!has_frame_) return false;
    std::swap(*out, latest_frame_);
    has_frame_ = false;
    return true;
  }

  void Stop() {
    running_.store(false);
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

 private:
  cv::VideoCapture* capture_;
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  cv::Mat latest_frame_;
  bool has_frame_ = false;
  bool failed_ = false;
  std::atomic<bool> running_{false};
};

}  // namespace

absl::Status RunMPPGraph() {
  ConfigureAutoXnnpackThreads();

  std::string calculator_graph_config_contents;
  ABSL_RETURN_IF_ERROR(mediapipe::file::GetContents(
      absl::GetFlag(FLAGS_calculator_graph_config_file),
      &calculator_graph_config_contents));
  ABSL_LOG(INFO) << "Get calculator graph config contents: "
                 << calculator_graph_config_contents;
  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          calculator_graph_config_contents);

  ABSL_LOG(INFO) << "Initialize the calculator graph.";
  mediapipe::CalculatorGraph graph;
  ABSL_RETURN_IF_ERROR(graph.Initialize(config));

  ABSL_LOG(INFO) << "Initialize the camera or load the video.";
  cv::VideoCapture capture;
  const bool load_video = !absl::GetFlag(FLAGS_input_video_path).empty();
  const bool use_stdin = (absl::GetFlag(FLAGS_input_video_path) == "stdin");
  if (load_video && !use_stdin) {
    capture.open(absl::GetFlag(FLAGS_input_video_path));
  } else if (!use_stdin) {
#if defined(__linux__)
    // Force the V4L2 backend: OpenCV's default GStreamer backend is unreliable
    // on Ubuntu/Wayland (ignores resolution settings, delivers empty frames).
    capture.open(absl::GetFlag(FLAGS_camera_id), cv::CAP_V4L2);
    RET_CHECK(capture.isOpened())
        << "Failed to open webcam " << absl::GetFlag(FLAGS_camera_id)
        << " via V4L2.";
#elif defined(_WIN32)
    // Prefer DirectShow on Windows so MJPG/FPS hints apply cleanly; fall back to
    // CAP_ANY for MSMF-only camera drivers.
    if (!capture.open(absl::GetFlag(FLAGS_camera_id), cv::CAP_DSHOW)) {
      capture.open(absl::GetFlag(FLAGS_camera_id), cv::CAP_ANY);
    }
    RET_CHECK(capture.isOpened())
        << "Failed to open webcam " << absl::GetFlag(FLAGS_camera_id)
        << " via DirectShow/CAP_ANY.";
#elif defined(__APPLE__)
    if (!capture.open(absl::GetFlag(FLAGS_camera_id), cv::CAP_AVFOUNDATION)) {
      capture.open(absl::GetFlag(FLAGS_camera_id), cv::CAP_ANY);
    }
    RET_CHECK(capture.isOpened())
        << "Failed to open webcam " << absl::GetFlag(FLAGS_camera_id)
        << " via AVFoundation/CAP_ANY.";
#else
    capture.open(absl::GetFlag(FLAGS_camera_id), cv::CAP_ANY);
    RET_CHECK(capture.isOpened())
        << "Failed to open webcam " << absl::GetFlag(FLAGS_camera_id);
#endif
    // Keep only the newest frame in the driver buffer.
    capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
    const int target_fps = std::max(1, absl::GetFlag(FLAGS_target_fps));
    if (target_fps > 30) {
      // Most UVC webcams limit uncompressed YUYV to 30 FPS and require MJPG
      // to unlock 60 FPS at 640x480.
      capture.set(cv::CAP_PROP_FOURCC,
                  cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    }
    capture.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    capture.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    capture.set(cv::CAP_PROP_FPS, target_fps);
    DisableV4L2DynamicFramerate(absl::GetFlag(FLAGS_camera_id));
    ABSL_LOG(INFO) << "Webcam opened: "
                   << capture.get(cv::CAP_PROP_FRAME_WIDTH) << "x"
                   << capture.get(cv::CAP_PROP_FRAME_HEIGHT) << " @ "
                   << capture.get(cv::CAP_PROP_FPS) << " fps";
  }
  if (!use_stdin) {
    RET_CHECK(capture.isOpened());
  }

  cv::VideoWriter writer;
  const bool save_video = !absl::GetFlag(FLAGS_output_video_path).empty();
  const bool show_gui = !save_video && !absl::GetFlag(FLAGS_headless);
  if (show_gui) {
    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
  }

  ABSL_LOG(INFO) << "Start running the calculator graph.";
  ABSL_ASSIGN_OR_RETURN(mediapipe::OutputStreamPoller poller,
                        graph.AddOutputStreamPoller(kOutputStream));

  const bool log_json = absl::GetFlag(FLAGS_enable_landmark_json_log);
  ABSL_RETURN_IF_ERROR(graph.ObserveOutputStream(
      kLandmarksStream,
      [log_json](const mediapipe::Packet& packet) -> absl::Status {
        if (!log_json || packet.IsEmpty()) return absl::OkStatus();
        if (packet.ValidateAsType<std::vector<mediapipe::LandmarkList>>().ok()) {
          const auto& landmarks_vec =
              packet.Get<std::vector<mediapipe::LandmarkList>>();
          if (!landmarks_vec.empty() && landmarks_vec[0].landmark_size() > 0) {
            const auto& nose = landmarks_vec[0].landmark(0);
            ABSL_LOG(INFO) << "Nose coordinate: (" << nose.x() << ", "
                           << nose.y() << "), score: " << nose.visibility();
          }
        } else if (packet
                       .ValidateAsType<
                           std::vector<mediapipe::NormalizedLandmarkList>>()
                       .ok()) {
          const auto& landmarks_vec =
              packet.Get<std::vector<mediapipe::NormalizedLandmarkList>>();
          if (!landmarks_vec.empty() && landmarks_vec[0].landmark_size() > 0) {
            const auto& nose = landmarks_vec[0].landmark(0);
            ABSL_LOG(INFO) << "Nose coordinate (norm vec): (" << nose.x()
                           << ", " << nose.y()
                           << "), score: " << nose.visibility();
          }
        } else {
          const auto& landmarks =
              packet.Get<mediapipe::NormalizedLandmarkList>();
          if (landmarks.landmark_size() > 0) {
            std::string json = "LANDMARKS_JSON:[";
            for (int i = 0; i < landmarks.landmark_size(); ++i) {
              const auto& lm = landmarks.landmark(i);
              json += "{\"i\":" + std::to_string(i) +
                      ",\"x\":" + std::to_string(lm.x()) +
                      ",\"y\":" + std::to_string(lm.y()) +
                      ",\"z\":" + std::to_string(lm.z()) +
                      ",\"v\":" + std::to_string(lm.visibility()) + "}";
              if (i < landmarks.landmark_size() - 1) json += ",";
            }
            json += "]";
            ABSL_LOG(INFO) << json;
          }
        }
        return absl::OkStatus();
      }));
  ABSL_RETURN_IF_ERROR(graph.StartRun({}));

  const bool use_async_webcam = !load_video && !use_stdin;
  std::unique_ptr<AsyncWebcamGrabber> webcam_grabber;
  if (use_async_webcam) {
    webcam_grabber = std::make_unique<AsyncWebcamGrabber>(&capture);
    webcam_grabber->Start();
  }

  // On video/stdin, overlap 2 frames in flight; on live webcam, keep 1 frame
  // in flight so graph latency measurements exclude inter-frame camera waits
  // while AsyncWebcamGrabber still overlaps V4L2 capture on its own thread.
  const int pipeline_depth = use_async_webcam ? 1 : 2;
  int in_flight = 0;
  bool grab_frames = true;
  int64_t last_timestamp_us = -1;

  const bool show_fps = absl::GetFlag(FLAGS_show_fps);
  double ema_fps = 0.0;
  double ema_pipe_ms = 0.0;
  int64_t total_frames_out = 0;
  const auto run_start = std::chrono::steady_clock::now();
  auto prev_out_time = run_start;
  std::deque<std::chrono::steady_clock::time_point> inflight_enqueued_at;
  cv::Mat output_frame_mat;
  cv::Mat camera_frame;
  cv::Mat camera_frame_raw;

  auto consume_one_output = [&]() -> absl::Status {
    mediapipe::Packet packet;
    if (!poller.Next(&packet)) {
      grab_frames = false;
      return absl::OkStatus();
    }
    --in_flight;
    ++total_frames_out;

    const auto now = std::chrono::steady_clock::now();
    if (!inflight_enqueued_at.empty()) {
      const double pipe_ms =
          std::chrono::duration<double, std::milli>(now - inflight_enqueued_at.front())
              .count();
      inflight_enqueued_at.pop_front();
      ema_pipe_ms =
          (ema_pipe_ms <= 0.0) ? pipe_ms : (0.9 * ema_pipe_ms + 0.1 * pipe_ms);
    }
    const double pipe_fps = (ema_pipe_ms > 1e-3) ? (1000.0 / ema_pipe_ms) : 0.0;

    const double dt_sec =
        std::chrono::duration<double>(now - prev_out_time).count();
    prev_out_time = now;
    if (dt_sec > 1e-6) {
      const double inst_fps = 1.0 / dt_sec;
      ema_fps = (ema_fps <= 0.0) ? inst_fps : (0.9 * ema_fps + 0.1 * inst_fps);
    }

    const auto& output_frame = packet.Get<mediapipe::ImageFrame>();
    cv::Mat output_frame_rgb = mediapipe::formats::MatView(&output_frame);
    cv::cvtColor(output_frame_rgb, output_frame_mat, cv::COLOR_RGB2BGR);

    if (show_fps && (show_gui || save_video)) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(1) << "Stream: " << ema_fps
          << " FPS | Pipe: " << pipe_fps << " FPS (" << ema_pipe_ms << " ms)";
      cv::putText(output_frame_mat, oss.str(), cv::Point(12, 28),
                  cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 0, 0), 3,
                  cv::LINE_AA);
      cv::putText(output_frame_mat, oss.str(), cv::Point(12, 28),
                  cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 255, 128), 2,
                  cv::LINE_AA);
    }

    if (total_frames_out % 60 == 0) {
      ABSL_LOG(INFO) << "Throughput: stream=" << std::fixed
                     << std::setprecision(1) << ema_fps
                     << " FPS, pipeline=" << pipe_fps << " FPS ("
                     << ema_pipe_ms << " ms/frame, frames="
                     << total_frames_out << ")";
    }

    if (save_video) {
      if (!writer.isOpened()) {
        ABSL_LOG(INFO) << "Prepare video writer.";
        double fps = capture.get(cv::CAP_PROP_FPS);
        if (fps <= 0.0) fps = 30.0;
        writer.open(absl::GetFlag(FLAGS_output_video_path),
                    mediapipe::fourcc('a', 'v', 'c', '1'),
                    fps, output_frame_mat.size());
        RET_CHECK(writer.isOpened());
      }
      writer.write(output_frame_mat);
    } else if (show_gui) {
      cv::imshow(kWindowName, output_frame_mat);
      const int pressed_key = cv::waitKey(1);
      if (pressed_key >= 0 && pressed_key != 255) grab_frames = false;
    }
    return absl::OkStatus();
  };

  ABSL_LOG(INFO) << "Start grabbing and processing frames.";
  while (grab_frames) {
    if (use_stdin) {
      uint32_t size = 0;
      std::cin.read(reinterpret_cast<char*>(&size), sizeof(size));
      if (std::cin.eof() || std::cin.fail()) break;
      std::vector<char> buffer(size);
      std::cin.read(buffer.data(), size);
      camera_frame_raw = cv::imdecode(buffer, cv::IMREAD_COLOR);
    } else if (use_async_webcam) {
      if (!webcam_grabber->PopLatest(&camera_frame_raw)) {
        ABSL_LOG(ERROR) << "Webcam stream ended or failed.";
        break;
      }
    } else {
      capture >> camera_frame_raw;
    }

    if (camera_frame_raw.empty()) {
      ABSL_LOG(INFO) << "Empty frame, end of video reached.";
      break;
    }

    cv::cvtColor(camera_frame_raw, camera_frame, cv::COLOR_BGR2RGB);
    if (!load_video && !use_stdin) {
      cv::flip(camera_frame, camera_frame, /*flipcode=HORIZONTAL*/ 1);
    }

    auto input_frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, camera_frame.cols, camera_frame.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    cv::Mat input_frame_mat = mediapipe::formats::MatView(input_frame.get());
    camera_frame.copyTo(input_frame_mat);

    const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
    int64_t frame_timestamp_us = std::max(now_us, last_timestamp_us + 1);
    last_timestamp_us = frame_timestamp_us;

    inflight_enqueued_at.push_back(std::chrono::steady_clock::now());
    ABSL_RETURN_IF_ERROR(graph.AddPacketToInputStream(
        kInputStream, mediapipe::Adopt(input_frame.release())
                          .At(mediapipe::Timestamp(frame_timestamp_us))));
    ++in_flight;

    if (in_flight >= pipeline_depth) {
      ABSL_RETURN_IF_ERROR(consume_one_output());
    }
  }

  if (webcam_grabber) {
    webcam_grabber->Stop();
  }

  ABSL_LOG(INFO) << "Shutting down.";
  ABSL_RETURN_IF_ERROR(graph.CloseInputStream(kInputStream));
  while (in_flight > 0) {
    ABSL_RETURN_IF_ERROR(consume_one_output());
  }
  if (writer.isOpened()) writer.release();
  ABSL_RETURN_IF_ERROR(graph.WaitUntilDone());

  const double total_sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start)
          .count();
  if (total_sec > 0.0 && total_frames_out > 0) {
    ABSL_LOG(INFO) << "Average end-to-end throughput: " << std::fixed
                   << std::setprecision(2) << (total_frames_out / total_sec)
                   << " FPS (" << total_frames_out << " frames in "
                   << total_sec << " s)";
  }
  return absl::OkStatus();
}

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::Status run_status = RunMPPGraph();
  if (!run_status.ok()) {
    ABSL_LOG(ERROR) << "Failed to run the graph: " << run_status.message();
    return EXIT_FAILURE;
  }
  ABSL_LOG(INFO) << "Success!";
  return EXIT_SUCCESS;
}
