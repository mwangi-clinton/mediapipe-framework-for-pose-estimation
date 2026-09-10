# custom/calculators/golfpose/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "letterbox_padding_info",
    hdrs = ["letterbox_padding_info.h"],
)

cc_library(
    name = "golfpose_detector_preprocessing_calculator",
    srcs = ["golfpose_detector_preprocessing_calculator.cc"],
    alwayslink = 1,
    deps = [
        ":letterbox_padding_info",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:opencv_imgproc",
    ],
)

cc_library(
    name = "golfpose_detector_postprocessing_calculator",
    srcs = ["golfpose_detector_postprocessing_calculator.cc"],
    alwayslink = 1,
    deps = [
        ":letterbox_padding_info",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:location_data_cc_proto",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
    ],
)

cc_library(
    name = "golfpose_detection_renderer_calculator",
    srcs = ["golfpose_detection_renderer_calculator.cc"],
    alwayslink = 1,
    deps = [
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/formats:location_data_cc_proto",
        "//mediapipe/framework/port:opencv_imgproc",
    ],
)

cc_library(
    name = "golfpose_detector_2cls_postprocessing_calculator",
    srcs = ["golfpose_detector_2cls_postprocessing_calculator.cc"],
    alwayslink = 1,
    deps = [
        ":letterbox_padding_info",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:location_data_cc_proto",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
    ],
)

cc_library(
    name = "dekr_heatmap_decoding_calculator",
    srcs = ["dekr_heatmap_decoding_calculator.cc"],
    hdrs = ["dekr_heatmap_decoding_calculator.h"],
    alwayslink = 1,
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
    ],
)

cc_library(
    name = "golfpose_calculators",
    deps = [
        ":dekr_heatmap_decoding_calculator",
        ":golfpose_detection_renderer_calculator",
        ":golfpose_detector_2cls_postprocessing_calculator",
        ":golfpose_detector_postprocessing_calculator",
        ":golfpose_detector_preprocessing_calculator",
    ],
)
