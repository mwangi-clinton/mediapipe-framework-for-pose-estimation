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
// Desktop C++ application for real-time golfer detection using GolfPose YOLOX
// and MediaPipe.
//
// Architecture:
//   - Main thread  : reads camera at native FPS, renders boxes, shows window
//   - Infer thread : owns the MediaPipe graph; processes one frame at a time
//                    and publishes the latest detections via a shared mutex.
//   This decoupling means the display is always smooth even when inference
//   takes 700 ms on CPU.

#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/absl_log.h"
#include "absl/strings/str_format.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/detection.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/location_data.pb.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/opencv_highgui_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/opencv_video_inc.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"
#include "mediapipe/util/resource_util.h"

constexpr char kInputStream[] = "input_video";
constexpr char kOutputStream[] = "output_video";
constexpr char kWindowName[] = "GolfPose Golfer Detection";

ABSL_FLAG(std::string, calculator_graph_config_file,
          "custom/graphs/golfpose/golfpose_detection.pbtxt",
          "Path to file containing text format CalculatorGraphConfig proto.");
ABSL_FLAG(std::string, input_video_path, "",
          "Path to video file. If not specified, webcam is used.");
ABSL_FLAG(std::string, output_video_path, "",
          "Path to save output video (.mp4). If omitted, displays live window.");
ABSL_FLAG(int, camera_id, 0, "ID of the webcam to use (default: 0).");
ABSL_FLAG(double, score_threshold, 0.001,
          "Minimum confidence score threshold for golfer detection.");

// ── Shared state between main thread and inference thread ────────────────────

struct DetectionBox {
  float xmin, ymin, width, height, score;
};

struct SharedState {
  std::mutex mu;
  std::vector<DetectionBox> boxes;  // latest detections (protected by mu)
  cv::Mat infer_frame;              // frame queued for next inference run
  bool frame_ready = false;         // new frame waiting for inference
  double infer_fps = 0.0;           // inference FPS (protected by mu)
};

// ── Box styling ───────────────────────────────────────────────────────────────

void DrawBoxes(cv::Mat& img,
               const std::vector<DetectionBox>& boxes,
               double display_fps,
               double infer_fps) {
  const cv::Scalar kBoxColor(0, 230, 115);
  const cv::Scalar kLabelBg(0, 180, 80);
  const cv::Scalar kText(255, 255, 255);
  constexpr int kThick = 2;
  constexpr double kFontScale = 0.55;

  for (const auto& b : boxes) {
    int x1 = static_cast<int>(b.xmin * img.cols);
    int y1 = static_cast<int>(b.ymin * img.rows);
    int x2 = static_cast<int>((b.xmin + b.width) * img.cols);
    int y2 = static_cast<int>((b.ymin + b.height) * img.rows);
    x1 = std::max(0, std::min(img.cols - 1, x1));
    y1 = std::max(0, std::min(img.rows - 1, y1));
    x2 = std::max(0, std::min(img.cols - 1, x2));
    y2 = std::max(0, std::min(img.rows - 1, y2));

    cv::rectangle(img, {x1, y1}, {x2, y2}, kBoxColor, kThick, cv::LINE_AA);

    std::string label = absl::StrFormat("Golfer %.0f%%", b.score * 100.f);
    int baseline = 0;
    cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                  kFontScale, 1, &baseline);
    int ly1 = std::max(0, y1 - ts.height - 6);
    cv::rectangle(img, {x1, ly1}, {x1 + ts.width + 8, y1}, kLabelBg, -1);
    cv::putText(img, label, {x1 + 4, y1 - 4},
                cv::FONT_HERSHEY_SIMPLEX, kFontScale, kText, 1, cv::LINE_AA);
  }

  // HUD: display FPS (top) and inference FPS (bottom of top row)
  std::string hud = absl::StrFormat(
      "Display: %.0f fps  |  Infer: %.1f fps", display_fps, infer_fps);
  cv::putText(img, hud, {12, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
              cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(img, hud, {12, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
              cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
}

// ── Inference thread: runs the MediaPipe graph ────────────────────────────────

void InferenceThread(SharedState* state,
                     mediapipe::CalculatorGraph* graph,
                     mediapipe::OutputStreamPoller* poller,
                     std::atomic<bool>* running) {
  double avg_fps = 0.0;
  auto t_prev = absl::Now();

  while (running->load(std::memory_order_relaxed)) {
    cv::Mat frame;
    {
      std::lock_guard<std::mutex> lk(state->mu);
      if (!state->frame_ready) {
        // No new frame yet — spin with a small sleep
      } else {
        cv::swap(frame, state->infer_frame);
        state->frame_ready = false;
      }
    }

    if (frame.empty()) {
      absl::SleepFor(absl::Milliseconds(5));
      continue;
    }

    // Convert BGR→RGB (frame was captured as BGR by OpenCV)
    cv::Mat rgb;
    cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);

    auto mp_frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, rgb.cols, rgb.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    cv::Mat mp_mat = mediapipe::formats::MatView(mp_frame.get());
    rgb.copyTo(mp_mat);

    size_t ts_us = static_cast<double>(cv::getTickCount()) /
                   cv::getTickFrequency() * 1e6;

    absl::Status s = graph->AddPacketToInputStream(
        kInputStream,
        mediapipe::Adopt(mp_frame.release())
            .At(mediapipe::Timestamp(ts_us)));
    if (!s.ok()) {
      ABSL_LOG(WARNING) << "AddPacket: " << s.message();
      running->store(false, std::memory_order_relaxed);
      break;
    }

    // Retrieve rendered frame from graph (contains drawn bounding boxes)
    mediapipe::Packet pkt;
    if (!poller->Next(&pkt)) {
      running->store(false, std::memory_order_relaxed);
      break;
    }

    // Extract boxes from the rendered frame by querying the output_video
    // The renderer has already drawn on it; we read back detections by
    // inspecting the output ImageFrame pixels would be lossy — instead we
    // keep a detections side-channel via the graph's DETECTIONS output.
    // But since we dropped the detections poller, we parse the rendered frame
    // back to BGR and store it as the "annotated snapshot" for display.
    const auto& out_frame = pkt.Get<mediapipe::ImageFrame>();
    cv::Mat rendered;
    cv::cvtColor(mediapipe::formats::MatView(&out_frame), rendered,
                 cv::COLOR_RGB2BGR);

    // Compute inference FPS
    auto now = absl::Now();
    double dt_ms = absl::ToDoubleMilliseconds(now - t_prev);
    t_prev = now;
    double fps = (dt_ms > 0) ? 1000.0 / dt_ms : 0.0;
    avg_fps = (avg_fps == 0.0) ? fps : (0.85 * avg_fps + 0.15 * fps);

    // Publish rendered frame and fps for the display thread
    {
      std::lock_guard<std::mutex> lk(state->mu);
      // We repurpose infer_frame as the "last annotated output" for display
      cv::swap(state->infer_frame, rendered);
      state->frame_ready = true;   // reuse flag: "annotated frame available"
      state->infer_fps = avg_fps;
    }
  }
}

// ── Main ──────────────────────────────────────────────────────────────────────

absl::Status RunDetectionGraph() {
  std::string config_contents;
  ABSL_RETURN_IF_ERROR(mediapipe::file::GetContents(
      absl::GetFlag(FLAGS_calculator_graph_config_file), &config_contents));

  ABSL_LOG(INFO) << "Loading graph config: "
                 << absl::GetFlag(FLAGS_calculator_graph_config_file);

  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          config_contents);

  mediapipe::CalculatorGraph graph;
  ABSL_RETURN_IF_ERROR(graph.Initialize(config));

  // Open video source
  cv::VideoCapture cap;
  const bool load_video = !absl::GetFlag(FLAGS_input_video_path).empty();
  if (load_video) {
    cap.open(absl::GetFlag(FLAGS_input_video_path));
  } else {
    cap.open(absl::GetFlag(FLAGS_camera_id));
    // Keep V4L2 buffer tiny so we always get the latest frame
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 30);
  }
  RET_CHECK(cap.isOpened()) << "Failed to open video source.";

  // Setup output window / writer
  cv::VideoWriter writer;
  const bool save_video = !absl::GetFlag(FLAGS_output_video_path).empty();
  if (!save_video) {
    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
    cv::setWindowProperty(kWindowName, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
  }

  // Start the MediaPipe graph
  ABSL_ASSIGN_OR_RETURN(mediapipe::OutputStreamPoller poller,
                        graph.AddOutputStreamPoller(kOutputStream));
  ABSL_RETURN_IF_ERROR(graph.StartRun({}));

  ABSL_LOG(INFO) << "Graph started. Display thread running at camera FPS.";

  // Shared state between display thread (main) and inference thread
  SharedState state;
  std::atomic<bool> running{true};

  // ── Launch inference thread ───────────────────────────────────────────────
  std::thread infer_thread(InferenceThread, &state, &graph, &poller, &running);

  // ── Display loop (main thread, ~30 FPS) ───────────────────────────────────
  // Reads the latest camera frame; if a new annotated frame from the inference
  // thread is ready, switches to it; otherwise redraws last-known boxes on the
  // live camera frame so the window never stalls.
  cv::Mat last_annotated;   // last rendered frame from inference thread
  double display_fps = 0.0;
  double infer_fps   = 0.0;
  auto t_disp = absl::Now();

  // For the "draw boxes on live frame" fallback
  std::vector<DetectionBox> last_boxes;

  // Separate shared state for the annotated output from inference thread
  // We re-use state.infer_frame / state.frame_ready for the result channel.
  // To avoid confusion rename via a clearer flow:
  //   - Camera→Infer: we push via a second sub-state
  //   - Infer→Display: we read from state.infer_frame when frame_ready==true
  //   We need a second channel for camera→infer.

  // Actually simplify: use two separate shared pairs.
  std::mutex cam2infer_mu;
  cv::Mat cam2infer_frame;
  bool cam2infer_ready = false;

  std::mutex infer2disp_mu;
  cv::Mat infer2disp_frame;
  bool infer2disp_ready = false;
  double shared_infer_fps = 0.0;

  // Restart inference thread with correct channels
  running.store(false);
  infer_thread.join();

  // ── Relaunch with clean two-channel design ────────────────────────────────
  running.store(true);

  std::thread infer_thread2([&]() {
    double avg_fps2 = 0.0;
    auto tp = absl::Now();

    while (running.load(std::memory_order_relaxed)) {
      cv::Mat frame;
      {
        std::lock_guard<std::mutex> lk(cam2infer_mu);
        if (cam2infer_ready) {
          cv::swap(frame, cam2infer_frame);
          cam2infer_ready = false;
        }
      }

      if (frame.empty()) {
        absl::SleepFor(absl::Milliseconds(4));
        continue;
      }

      // BGR → RGB for MediaPipe
      cv::Mat rgb;
      cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);
      if (!load_video) cv::flip(rgb, rgb, 1);

      auto mp_frame = std::make_unique<mediapipe::ImageFrame>(
          mediapipe::ImageFormat::SRGB, rgb.cols, rgb.rows,
          mediapipe::ImageFrame::kDefaultAlignmentBoundary);
      cv::Mat mp_mat = mediapipe::formats::MatView(mp_frame.get());
      rgb.copyTo(mp_mat);

      size_t ts_us = static_cast<double>(cv::getTickCount()) /
                     cv::getTickFrequency() * 1e6;

      absl::Status s = graph.AddPacketToInputStream(
          kInputStream,
          mediapipe::Adopt(mp_frame.release())
              .At(mediapipe::Timestamp(ts_us)));
      if (!s.ok()) {
        ABSL_LOG(WARNING) << "AddPacket: " << s.message();
        running.store(false, std::memory_order_relaxed);
        break;
      }

      mediapipe::Packet pkt;
      if (!poller.Next(&pkt)) {
        running.store(false, std::memory_order_relaxed);
        break;
      }

      const auto& out = pkt.Get<mediapipe::ImageFrame>();
      cv::Mat rendered;
      cv::cvtColor(mediapipe::formats::MatView(&out), rendered,
                   cv::COLOR_RGB2BGR);

      auto now2 = absl::Now();
      double dt = absl::ToDoubleMilliseconds(now2 - tp);
      tp = now2;
      double ifps = (dt > 0) ? 1000.0 / dt : 0.0;
      avg_fps2 = (avg_fps2 == 0.0) ? ifps : (0.85 * avg_fps2 + 0.15 * ifps);

      {
        std::lock_guard<std::mutex> lk(infer2disp_mu);
        cv::swap(infer2disp_frame, rendered);
        infer2disp_ready = true;
        shared_infer_fps = avg_fps2;
      }
    }
  });

  // ── Camera capture: separate thread draining V4L2 ────────────────────────
  std::mutex cam_mu;
  cv::Mat cam_latest;
  bool cam_ready = false;

  std::thread cam_thread([&]() {
    while (running.load(std::memory_order_relaxed)) {
      cv::Mat f;
      if (!cap.read(f) || f.empty()) {
        absl::SleepFor(absl::Milliseconds(2));
        continue;
      }
      {
        std::lock_guard<std::mutex> lk(cam_mu);
        cv::swap(cam_latest, f);
        cam_ready = true;
      }
    }
  });

  // ── Main display loop ─────────────────────────────────────────────────────
  cv::Mat display_frame;   // what we show in the window
  bool has_annotated = false;

  while (running.load(std::memory_order_relaxed)) {
    // 1. Grab latest raw camera frame for the display
    cv::Mat raw;
    {
      std::lock_guard<std::mutex> lk(cam_mu);
      if (cam_ready) {
        cv::swap(raw, cam_latest);
        cam_ready = false;
      }
    }

    if (!raw.empty()) {
      // 2. Push the latest camera frame to the inference thread.
      //    Use swap instead of copyTo — raw is not used after this point
      //    in this iteration, and swap is O(1) vs copyTo's O(N) memcpy.
      {
        std::lock_guard<std::mutex> lk(cam2infer_mu);
        cv::swap(raw, cam2infer_frame);  // O(1), no memcpy
        cam2infer_ready = true;
      }
    }

    // 3. Check if inference thread produced a new annotated frame
    {
      std::lock_guard<std::mutex> lk(infer2disp_mu);
      if (infer2disp_ready) {
        cv::swap(display_frame, infer2disp_frame);
        infer2disp_ready = false;
        has_annotated = true;
        infer_fps = shared_infer_fps;
      }
    }

    // 4. If no annotated frame yet, show raw camera frame with "Detecting…"
    cv::Mat to_show;
    if (has_annotated && !display_frame.empty()) {
      to_show = display_frame.clone();
    } else if (!raw.empty()) {
      to_show = raw.clone();
    } else {
      cv::waitKey(1);
      continue;
    }

    // 5. Compute display FPS
    auto now_d = absl::Now();
    double dt_d = absl::ToDoubleMilliseconds(now_d - t_disp);
    t_disp = now_d;
    double dfps = (dt_d > 0) ? 1000.0 / dt_d : 0.0;
    display_fps = (display_fps == 0.0) ? dfps : (0.9 * display_fps + 0.1 * dfps);

    // 6. Overlay HUD (infer FPS is the important number for the user)
    std::string hud = absl::StrFormat(
        "Display: %.0f fps  |  Infer: %.1f fps", display_fps, infer_fps);
    cv::putText(to_show, hud, {12, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(to_show, hud, {12, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 255, 255), 1, cv::LINE_AA);

    if (save_video) {
      if (!writer.isOpened()) {
        writer.open(absl::GetFlag(FLAGS_output_video_path),
                    mediapipe::fourcc('a', 'v', 'c', '1'), 30.0,
                    to_show.size());
        RET_CHECK(writer.isOpened()) << "Could not open video writer.";
      }
      writer.write(to_show);
    } else {
      cv::imshow(kWindowName, to_show);
      if (cv::waitKey(1) >= 0) {
        running.store(false, std::memory_order_relaxed);
      }
    }
  }

  running.store(false, std::memory_order_relaxed);
  cam_thread.join();
  infer_thread2.join();

  ABSL_LOG(INFO) << "Closing graph...";
  if (writer.isOpened()) writer.release();
  ABSL_RETURN_IF_ERROR(graph.CloseInputStream(kInputStream));
  return graph.WaitUntilDone();
}

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::Status status = RunDetectionGraph();
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Pipeline failed: " << status.message();
    return EXIT_FAILURE;
  }
  ABSL_LOG(INFO) << "Completed successfully.";
  return EXIT_SUCCESS;
}
