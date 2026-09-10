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
// Desktop C++ application for GolfPose 2D Bottom-Up (DEKR) pose estimation.
// Runs the golf_pose_2d_bu.pbtxt MediaPipe graph with support for selectable
// camera ID or video file input.

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/absl_log.h"
#include "absl/strings/str_format.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_frame_opencv.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/opencv_highgui_inc.h"
#include "mediapipe/framework/port/opencv_imgproc_inc.h"
#include "mediapipe/framework/port/opencv_video_inc.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"
#include "mediapipe/util/resource_util.h"

constexpr char kInputStream[]         = "input_video";
constexpr char kOutputStream[]        = "output_video";
constexpr char kPersonLandmarks[]     = "person_pose_landmarks";
constexpr char kClubLandmarks[]       = "club_pose_landmarks";
constexpr char kWindowName[]          = "GolfPose 2D Bottom-Up (DEKR)";

ABSL_FLAG(std::string, calculator_graph_config_file,
          "custom/graphs/golfpose/golf_pose_2d_bu.pbtxt",
          "Path to file containing text format CalculatorGraphConfig proto.");
ABSL_FLAG(std::string, input_video_path, "",
          "Path to video file. If not provided, webcam is used.");
ABSL_FLAG(std::string, output_video_path, "",
          "Path to save output video (.mp4). If omitted, displays live window.");
ABSL_FLAG(int, camera_id, 0,
          "ID of the webcam to use (0, 1, 2, ...).");
ABSL_FLAG(bool, flip_camera, true,
          "Whether to flip webcam frames horizontally.");

absl::Status RunMPPGraph() {
  std::string calculator_graph_config_contents;
  ABSL_RETURN_IF_ERROR(mediapipe::file::GetContents(
      absl::GetFlag(FLAGS_calculator_graph_config_file),
      &calculator_graph_config_contents));
  ABSL_LOG(INFO) << "Loaded calculator graph config from: "
                 << absl::GetFlag(FLAGS_calculator_graph_config_file);

  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          calculator_graph_config_contents);

  ABSL_LOG(INFO) << "Initializing the MediaPipe calculator graph...";
  mediapipe::CalculatorGraph graph;
  ABSL_RETURN_IF_ERROR(graph.Initialize(config));

  cv::VideoCapture capture;
  const bool load_video = !absl::GetFlag(FLAGS_input_video_path).empty();
  const int camera_id = absl::GetFlag(FLAGS_camera_id);

  if (load_video) {
    ABSL_LOG(INFO) << "Opening input video file: "
                   << absl::GetFlag(FLAGS_input_video_path);
    capture.open(absl::GetFlag(FLAGS_input_video_path));
  } else {
    ABSL_LOG(INFO) << "Opening webcam with camera ID: " << camera_id;
    capture.open(camera_id);
    // Keep only the newest frame in the driver buffer to prevent display latency lag.
    capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
  }
  RET_CHECK(capture.isOpened())
      << "Failed to open "
      << (load_video ? "video: " + absl::GetFlag(FLAGS_input_video_path)
                     : "camera ID: " + std::to_string(camera_id));

  cv::VideoWriter writer;
  const bool save_video = !absl::GetFlag(FLAGS_output_video_path).empty();
  if (!save_video) {
    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
#if (CV_MAJOR_VERSION >= 3) && (CV_MINOR_VERSION >= 2)
    if (!load_video) {
      capture.set(cv::CAP_PROP_FRAME_WIDTH, 640);
      capture.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
      capture.set(cv::CAP_PROP_FPS, 30);
    }
#endif
  }

  ABSL_LOG(INFO) << "Connecting output pollers...";
  ABSL_ASSIGN_OR_RETURN(mediapipe::OutputStreamPoller poller,
                        graph.AddOutputStreamPoller(kOutputStream));

  std::unique_ptr<mediapipe::OutputStreamPoller> person_poller;
  auto person_poller_or = graph.AddOutputStreamPoller(kPersonLandmarks);
  if (person_poller_or.ok()) {
    person_poller = std::make_unique<mediapipe::OutputStreamPoller>(
        std::move(person_poller_or.value()));
  }

  std::unique_ptr<mediapipe::OutputStreamPoller> club_poller;
  auto club_poller_or = graph.AddOutputStreamPoller(kClubLandmarks);
  if (club_poller_or.ok()) {
    club_poller = std::make_unique<mediapipe::OutputStreamPoller>(
        std::move(club_poller_or.value()));
  }

  ABSL_LOG(INFO) << "Starting graph execution...";
  ABSL_RETURN_IF_ERROR(graph.StartRun({}));

  ABSL_LOG(INFO) << "Processing video stream. Press ESC or 'q' to quit.";
  bool grab_frames = true;
  int empty_frame_count = 0;
  absl::Time last_time = absl::Now();
  int frame_count = 0;
  double fps = 0.0;

  while (grab_frames) {
    cv::Mat camera_frame_raw;
    capture >> camera_frame_raw;
    if (camera_frame_raw.empty()) {
      if (!load_video) {
        empty_frame_count++;
        if (empty_frame_count > 100) {
          ABSL_LOG(ERROR) << "Camera stopped sending frames; aborting.";
          break;
        }
        absl::SleepFor(absl::Milliseconds(10));
        continue;
      }
      ABSL_LOG(INFO) << "End of video stream reached.";
      break;
    }
    empty_frame_count = 0;

    cv::Mat camera_frame;
    cv::cvtColor(camera_frame_raw, camera_frame, cv::COLOR_BGR2RGB);
    if (!load_video && absl::GetFlag(FLAGS_flip_camera)) {
      cv::flip(camera_frame, camera_frame, /*flipcode=HORIZONTAL*/ 1);
    }

    // Wrap cv::Mat into MediaPipe ImageFrame.
    auto input_frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, camera_frame.cols, camera_frame.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    cv::Mat input_frame_mat = mediapipe::formats::MatView(input_frame.get());
    camera_frame.copyTo(input_frame_mat);

    // Send frame with microsecond timestamp.
    size_t frame_timestamp_us =
        static_cast<size_t>(cv::getTickCount() / cv::getTickFrequency() * 1e6);
    ABSL_RETURN_IF_ERROR(graph.AddPacketToInputStream(
        kInputStream, mediapipe::Adopt(input_frame.release())
                          .At(mediapipe::Timestamp(frame_timestamp_us))));

    // Fetch rendered output video frame.
    mediapipe::Packet packet;
    if (!poller.Next(&packet)) break;
    auto& output_frame = packet.Get<mediapipe::ImageFrame>();

    // Check optional landmarks packets for logging/status.
    int person_kpts_count = 0;
    if (person_poller) {
      mediapipe::Packet p_pkt;
      if (person_poller->Next(&p_pkt) && !p_pkt.IsEmpty()) {
        const auto& p_list = p_pkt.Get<std::vector<mediapipe::NormalizedLandmarkList>>();
        if (!p_list.empty()) person_kpts_count = p_list[0].landmark_size();
      }
    }

    int club_kpts_count = 0;
    if (club_poller) {
      mediapipe::Packet c_pkt;
      if (club_poller->Next(&c_pkt) && !c_pkt.IsEmpty()) {
        const auto& c_list = c_pkt.Get<std::vector<mediapipe::NormalizedLandmarkList>>();
        if (!c_list.empty()) club_kpts_count = c_list[0].landmark_size();
      }
    }

    // Convert output frame back to OpenCV BGR.
    cv::Mat output_frame_mat = mediapipe::formats::MatView(&output_frame);
    cv::Mat display_mat;
    cv::cvtColor(output_frame_mat, display_mat, cv::COLOR_RGB2BGR);

    // Calculate FPS.
    frame_count++;
    absl::Time now = absl::Now();
    absl::Duration elapsed = now - last_time;
    if (elapsed >= absl::Seconds(1)) {
      fps = frame_count / absl::ToDoubleSeconds(elapsed);
      frame_count = 0;
      last_time = now;
    }

    // Render HUD overlay (FPS & detection status).
    std::string hud_fps = absl::StrFormat("FPS: %.1f | Camera: %d", fps, camera_id);
    std::string hud_det = absl::StrFormat("Person Kpts: %d | Club Kpts: %d",
                                          person_kpts_count, club_kpts_count);

    cv::putText(display_mat, hud_fps, cv::Point(20, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(display_mat, hud_fps, cv::Point(20, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);

    cv::putText(display_mat, hud_det, cv::Point(20, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(display_mat, hud_det, cv::Point(20, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 120), 1, cv::LINE_AA);

    if (save_video) {
      if (!writer.isOpened()) {
        ABSL_LOG(INFO) << "Opening output video writer: "
                       << absl::GetFlag(FLAGS_output_video_path);
        double video_fps = capture.get(cv::CAP_PROP_FPS);
        if (video_fps <= 0.0) video_fps = 30.0;
        writer.open(absl::GetFlag(FLAGS_output_video_path),
                    mediapipe::fourcc('a', 'v', 'c', '1'),  // .mp4
                    video_fps, display_mat.size());
        RET_CHECK(writer.isOpened())
            << "Failed to open video writer for "
            << absl::GetFlag(FLAGS_output_video_path);
      }
      writer.write(display_mat);
    } else {
      cv::imshow(kWindowName, display_mat);
      const int key = cv::waitKey(1);
      if (key == 27 || key == 'q' || key == 'Q') {  // ESC or 'q'
        grab_frames = false;
      } else if (key == 's' || key == 'S') {
        std::string filename = "golfpose_bu_snapshot.jpg";
        cv::imwrite(filename, display_mat);
        ABSL_LOG(INFO) << "Saved snapshot to " << filename;
      }
    }
  }

  ABSL_LOG(INFO) << "Shutting down...";
  if (writer.isOpened()) writer.release();
  ABSL_RETURN_IF_ERROR(graph.CloseInputStream(kInputStream));
  return graph.WaitUntilDone();
}

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::Status status = RunMPPGraph();
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Execution failed: " << status.message();
    return EXIT_FAILURE;
  }
  ABSL_LOG(INFO) << "Completed successfully.";
  return EXIT_SUCCESS;
}
