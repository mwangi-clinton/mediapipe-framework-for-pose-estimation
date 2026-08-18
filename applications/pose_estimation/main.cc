// applications/pose_estimation/main.cc
//
// Entry point for the custom pose estimation pipeline.
// This runner loads the MediaPipe graph defined in
//   custom/graphs/pose_estimation.pbtxt
// and processes input from a video file or webcam.
//
// Build with:
//   bazel build //applications/pose_estimation:pose_estimation_main
//
// Run with:
//   bazel-bin/applications/pose_estimation/pose_estimation_main \
//       --calculator_graph_config_file=custom/graphs/pose_estimation.pbtxt \
//       --input_video_path=<path/to/video.mp4>

#include <cstdlib>
#include <iostream>
#include <string>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/absl_log.h"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/port/file_helpers.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"

ABSL_FLAG(std::string, calculator_graph_config_file, "",
          "Path to the .pbtxt MediaPipe graph config file.");
ABSL_FLAG(std::string, input_video_path, "",
          "Path to the input video file. Leave empty to use webcam (index 0).");

namespace pose_estimation {

absl::Status RunPipeline() {
  // 1. Load graph config ---------------------------------------------------
  std::string config_contents;
  MP_RETURN_IF_ERROR(mediapipe::file::GetContents(
      absl::GetFlag(FLAGS_calculator_graph_config_file), &config_contents));

  mediapipe::CalculatorGraphConfig config =
      mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(
          config_contents);

  // 2. Initialise graph ----------------------------------------------------
  mediapipe::CalculatorGraph graph;
  MP_RETURN_IF_ERROR(graph.Initialize(config));

  // 3. TODO: open video source (cv::VideoCapture) --------------------------
  //    Attach input frames to the "input_video" stream and collect outputs
  //    from the "output_video" / "pose_landmarks" streams.
  ABSL_LOG(INFO) << "Graph initialised. Implement video I/O here.";

  // 4. Run graph -----------------------------------------------------------
  MP_RETURN_IF_ERROR(graph.StartRun({}));
  MP_RETURN_IF_ERROR(graph.WaitUntilDone());

  return absl::OkStatus();
}

}  // namespace pose_estimation

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);

  absl::Status status = pose_estimation::RunPipeline();
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Pipeline failed: " << status.message();
    return EXIT_FAILURE;
  }

  ABSL_LOG(INFO) << "Pipeline completed successfully.";
  return EXIT_SUCCESS;
}
