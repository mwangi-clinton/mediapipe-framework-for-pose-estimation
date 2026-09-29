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
        "//custom/calculators/pose:keypoint_decoding_calculator",
        "//custom/calculators/pose:pose_renderer_calculator",
        "//custom/calculators/pose:full_image_rect_calculator",
        "//custom/calculators/pose:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# ── Human Pose: RTMCC/SimCC top-down pipeline ─────────────────────────────────

# Person detection subgraph (BlazePose person detector, CPU).
mediapipe_simple_subgraph(
    name = "person_detection_cpu_subgraph",
    graph = "human_pose/top_down/subgraph/person_detection_cpu.pbtxt",
    register_as = "PersonDetectionCpu",
    deps = [
        "//mediapipe/calculators/tensor:image_to_tensor_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
        "//mediapipe/calculators/tensor:tensors_to_detections_calculator",
        "//mediapipe/calculators/tflite:ssd_anchors_calculator",
        "//mediapipe/calculators/util:detection_letterbox_removal_calculator",
        "//mediapipe/calculators/util:non_max_suppression_calculator",
    ],
)

# Top-down pose estimation graph with the custom SimCC/RTMCC model
# (custom/graphs/human_pose/top_down/pose_estimation_rtmcc.pbtxt).
cc_library(
    name = "pose_estimation_rtmcc_graph",
    deps = [
        ":person_detection_cpu_subgraph",
        "//custom/calculators/pose_inference:tensors_to_simcc_landmarks_calculator",
        "//custom/calculators/pose:pose_renderer_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/core:gate_calculator",
        "//mediapipe/calculators/core:merge_calculator",
        "//mediapipe/calculators/core:packet_presence_calculator",
        "//mediapipe/calculators/core:previous_loopback_calculator",
        "//mediapipe/calculators/core:split_vector_calculator",
        "//mediapipe/calculators/image:image_properties_calculator",
        "//mediapipe/calculators/tensor:image_to_tensor_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
        "//mediapipe/calculators/util:alignment_points_to_rects_calculator",
        "//mediapipe/calculators/util:detections_to_rects_calculator",
        "//mediapipe/calculators/util:landmark_projection_calculator",
        "//mediapipe/calculators/util:landmarks_to_detection_calculator",
        "//mediapipe/calculators/util:rect_transformation_calculator",
        "//mediapipe/calculators/util:landmarks_smoothing_calculator",
        "//mediapipe/calculators/util:visibility_smoothing_calculator",
        "//custom/calculators/pose:landmarks_hold_calculator",
        "//custom/calculators/pose:mmpose_roi_calculator",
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
        "//mediapipe/calculators/core:constant_side_packet_calculator",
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
        "//custom/calculators/pose:keypoint_decoding_calculator",
        "//custom/calculators/pose:pose_renderer_calculator",
        "//custom/calculators/pose:udp_preprocessing_calculator",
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
        "//custom/calculators/pose:keypoint_decoding_calculator",
        "//custom/calculators/pose:pose_renderer_calculator",
        "//custom/calculators/pose:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)

# 2D Bottom-Up graph — DEKR (no detector)
cc_library(
    name = "golf_pose_2d_bu_graph",
    deps = [
        "//custom/calculators/golfpose:dekr_heatmap_decoding_calculator",
        "//custom/calculators/pose:pose_renderer_calculator",
        "//custom/calculators/pose:full_image_rect_calculator",
        "//custom/calculators/pose:udp_preprocessing_calculator",
        "//mediapipe/calculators/core:constant_side_packet_calculator",
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)
