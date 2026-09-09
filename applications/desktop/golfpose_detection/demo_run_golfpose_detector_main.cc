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
// Desktop C++ application for real-time golfer detection using GolfPose YOLOX and MediaPipe.

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/absl_log.h"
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
constexpr char kDetectionsStream[] = "detections";
constexpr char kWindowName[] = "GolfPose Golfer Detection";

ABSL_FLAG(std::string, calculator_graph_config_file,
          "custom/graphs/golfpose_detection.pbtxt",
          "Path to file containing text format CalculatorGraphConfig proto.");
ABSL_FLAG(std::string, input_video_path, "",
          "Path to video file. If not specified, webcam is used.");
ABSL_FLAG(std::string, output_video_path, "",
          "Path to save output video (.mp4). If omitted, displays live window.");
ABSL_FLAG(int, camera_id, 0, "ID of the webcam to use (default: 0).");

absl::Status RunDetectionGraph() {
  std::string calculator_graph_config_contents;
  ABSL_RETURN_IF_ERROR(mediapipe::file::GetContents(
      absl::GetFlag(FLAGS_calculator_graph_config_file),
      &calculator_graph_config_contents));

  ABSL_LOG(INFO) << "Loading calculator graph config: "
                 << absl::GetFlag(FLAGS_calculator_graph_config_file);

  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          calculator_graph_config_contents);

  ABSL_LOG(INFO) << "Initializing MediaPipe graph...";
  mediapipe::CalculatorGraph graph;
  ABSL_RETURN_IF_ERROR(graph.Initialize(config));

  cv::VideoCapture capture;
  const bool load_video = !absl::GetFlag(FLAGS_input_video_path).empty();
  if (load_video) {
    capture.open(absl::GetFlag(FLAGS_input_video_path));
  } else {
    capture.open(absl::GetFlag(FLAGS_camera_id));
    capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
  }
  RET_CHECK(capture.isOpened()) << "Failed to open video source.";

  cv::VideoWriter writer;
  const bool save_video = !absl::GetFlag(FLAGS_output_video_path).empty();
  if (!save_video) {
    cv::namedWindow(kWindowName, /*flags=WINDOW_AUTOSIZE*/ 1);
#if (CV_MAJOR_VERSION >= 3) && (CV_MINOR_VERSION >= 2)
    capture.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    capture.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    capture.set(cv::CAP_PROP_FPS, 30);
#endif
  }

  ABSL_LOG(INFO) << "Starting graph execution...";
  ABSL_ASSIGN_OR_RETURN(mediapipe::OutputStreamPoller poller,
                        graph.AddOutputStreamPoller(kOutputStream));
  ABSL_ASSIGN_OR_RETURN(mediapipe::OutputStreamPoller detections_poller,
                        graph.AddOutputStreamPoller(kDetectionsStream));
  ABSL_RETURN_IF_ERROR(graph.StartRun({}));

  ABSL_LOG(INFO) << "Processing video frames...";
  bool grab_frames = true;
  int empty_frame_count = 0;

  while (grab_frames) {
    cv::Mat camera_frame_raw;
    capture >> camera_frame_raw;
    if (camera_frame_raw.empty()) {
      if (!load_video) {
        empty_frame_count++;
        if (empty_frame_count > 100) {
          ABSL_LOG(ERROR) << "Too many empty frames from camera. Stopping.";
          break;
        }
        absl::SleepFor(absl::Milliseconds(30));
        continue;
      }
      ABSL_LOG(INFO) << "End of video stream reached.";
      break;
    }
    empty_frame_count = 0;

    cv::Mat camera_frame;
    cv::cvtColor(camera_frame_raw, camera_frame, cv::COLOR_BGR2RGB);
    if (!load_video) {
      cv::flip(camera_frame, camera_frame, /*flipcode=HORIZONTAL*/ 1);
    }

    auto input_frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, camera_frame.cols, camera_frame.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    cv::Mat input_frame_mat = mediapipe::formats::MatView(input_frame.get());
    camera_frame.copyTo(input_frame_mat);

    size_t frame_timestamp_us =
        static_cast<double>(cv::getTickCount()) / cv::getTickFrequency() * 1e6;

    ABSL_RETURN_IF_ERROR(graph.AddPacketToInputStream(
        kInputStream, mediapipe::Adopt(input_frame.release())
                          .At(mediapipe::Timestamp(frame_timestamp_us))));

    // Retrieve rendered video packet
    mediapipe::Packet packet;
    if (!poller.Next(&packet)) break;
    auto& output_frame = packet.Get<mediapipe::ImageFrame>();

    // Retrieve detections packet
    mediapipe::Packet det_packet;
    if (detections_poller.Next(&det_packet) && !det_packet.IsEmpty()) {
      const auto& detections =
          det_packet.Get<std::vector<mediapipe::Detection>>();
      for (size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];
        float score = (d.score_size() > 0) ? d.score(0) : 0.0f;
        if (d.has_location_data()) {
          const auto& bb = d.location_data().relative_bounding_box();
          ABSL_LOG(INFO) << "Detection [" << i << "]: " << (score * 100.0f)
                         << "% at [" << bb.xmin() << ", " << bb.ymin()
                         << ", " << bb.width() << ", " << bb.height() << "]";
        }
      }
    }

    cv::Mat output_frame_mat = mediapipe::formats::MatView(&output_frame);
    cv::cvtColor(output_frame_mat, output_frame_mat, cv::COLOR_RGB2BGR);

    if (save_video) {
      if (!writer.isOpened()) {
        writer.open(absl::GetFlag(FLAGS_output_video_path),
                    mediapipe::fourcc('a', 'v', 'c', '1'),
                    capture.get(cv::CAP_PROP_FPS), output_frame_mat.size());
        RET_CHECK(writer.isOpened()) << "Could not open video writer.";
      }
      writer.write(output_frame_mat);
    } else {
      cv::imshow(kWindowName, output_frame_mat);
      const int pressed_key = cv::waitKey(1);
      if (pressed_key >= 0 && pressed_key != 255) {
        grab_frames = false;
      }
    }
  }

  ABSL_LOG(INFO) << "Closing input stream and waiting for graph to finish...";
  if (writer.isOpened()) writer.release();
  ABSL_RETURN_IF_ERROR(graph.CloseInputStream(kInputStream));
  return graph.WaitUntilDone();
}

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::Status status = RunDetectionGraph();
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Pipeline execution failed: " << status.message();
    return EXIT_FAILURE;
  }
  ABSL_LOG(INFO) << "Completed successfully.";
  return EXIT_SUCCESS;
}
