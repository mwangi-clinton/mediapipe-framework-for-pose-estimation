# custom/graphs/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")
load(
    "//mediapipe/framework/tool:mediapipe_graph.bzl",
    "mediapipe_simple_subgraph",
)

package(default_visibility = ["//visibility:public"])

# ── Human Pose ───────────────────────────────────────────────────────────────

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

# ── GolfPose Subgraphs ────────────────────────────────────────────────────────

# 1-class detector subgraph (golfer-with-club as single box)
mediapipe_simple_subgraph(
    name = "golfpose_detector_subgraph",
    graph = "golfpose/subgraph/golfpose_detector_subgraph.pbtxt",
    register_as = "GolfPoseDetectorSubgraph",
    deps = [
        "//custom/calculators/golfpose:golfpose_calculators",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# 2-class detector subgraph (separate golfer + club boxes)
mediapipe_simple_subgraph(
    name = "golfpose_detector_2cls_subgraph",
    graph = "golfpose/subgraph/golfpose_detector_2cls_subgraph.pbtxt",
    register_as = "GolfPoseDetector2clsSubgraph",
    deps = [
        "//custom/calculators/golfpose:golfpose_calculators",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# ── GolfPose Graphs ───────────────────────────────────────────────────────────

# Detection-only graph (bounding boxes, no pose)
cc_library(
    name = "golfpose_detection_graph",
    deps = [
        ":golfpose_detector_subgraph",
        "//custom/calculators/golfpose:golfpose_calculators",
        "//mediapipe/calculators/core:flow_limiter_calculator",
    ],
)

# 2D Top-Down graph — 2-class path (separate golfer + club pose models)
cc_library(
    name = "golf_pose_2d_td_graph",
    deps = [
        ":golfpose_detector_2cls_subgraph",
        "//custom/calculators/golfpose:golfpose_calculators",
        "//custom/calculators/postprocessing:keypoint_decoding_calculator",
        "//custom/calculators/postprocessing:pose_renderer_calculator",
        "//custom/calculators/preprocessing:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# 2D Top-Down graph — 1-class path (combined golfer-with-club pose model)
cc_library(
    name = "golf_pose_2d_td_1cls_graph",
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

# 2D Bottom-Up graph — DEKR (no detector)
cc_library(
    name = "golf_pose_2d_bu_graph",
    deps = [
        "//custom/calculators/golfpose:dekr_heatmap_decoding_calculator",
        "//custom/calculators/postprocessing:pose_renderer_calculator",
        "//custom/calculators/preprocessing:full_image_rect_calculator",
        "//custom/calculators/preprocessing:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:constant_side_packet_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)
