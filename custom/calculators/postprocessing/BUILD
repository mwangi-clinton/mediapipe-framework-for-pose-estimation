# custom/calculators/postprocessing/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "keypoint_utils",
    srcs = ["keypoint_utils.cc"],
    hdrs = ["keypoint_utils.h"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "//mediapipe/framework/port:opencv_imgproc",
    ],
)

cc_library(
    name = "keypoint_decoding_calculator",
    srcs = ["keypoint_decoding_calculator.cc"],
    hdrs = ["keypoint_decoding_calculator.h"],
    alwayslink = 1,
    deps = [
        ":keypoint_utils",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
    ],
)

cc_library(
    name = "pose_renderer_calculator",
    srcs = ["pose_renderer_calculator.cc"],
    alwayslink = 1,
    deps = [
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/framework/port:ret_check",
    ],
)
