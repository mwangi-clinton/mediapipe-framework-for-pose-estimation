# custom/graphs/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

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
