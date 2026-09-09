# custom/graphs/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")
load(
    "//mediapipe/framework/tool:mediapipe_graph.bzl",
    "mediapipe_simple_subgraph",
)

package(default_visibility = ["//visibility:public"])

# Standalone pose estimation graph
cc_library(
    name = "pose_estimation_graph",
    deps = [
        "//custom/calculators/postprocessing:keypoint_decoding_calculator",
        "//custom/calculators/postprocessing:pose_renderer_calculator",
        "//custom/calculators/preprocessing:full_image_rect_calculator",
        "//custom/calculators/preprocessing:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# GolfPose detector subgraph registration
mediapipe_simple_subgraph(
    name = "golfpose_detector_subgraph",
    graph = "subgraph/golfpose_detector_subgraph.pbtxt",
    register_as = "GolfPoseDetectorSubgraph",
    deps = [
        "//custom/calculators/golfpose:golfpose_calculators",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# Standalone GolfPose detection graph
cc_library(
    name = "golfpose_detection_graph",
    deps = [
        ":golfpose_detector_subgraph",
        "//custom/calculators/golfpose:golfpose_calculators",
        "//mediapipe/calculators/core:flow_limiter_calculator",
    ],
)

# Full top-down 2D pose estimation graph using GolfPose detection
cc_library(
    name = "golf_pose_2d_td_graph",
    deps = [
        ":golfpose_detector_subgraph",
        "//custom/calculators/golfpose:golfpose_calculators",
        "//custom/calculators/postprocessing:keypoint_decoding_calculator",
        "//custom/calculators/postprocessing:pose_renderer_calculator",
        "//custom/calculators/preprocessing:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)
