# custom/calculators/pose/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")
load(
    "//mediapipe/framework/tool:mediapipe_proto.bzl",
    "mediapipe_proto_library",
)

package(default_visibility = ["//visibility:public"])

mediapipe_proto_library(
    name = "landmarks_hold_calculator_proto",
    srcs = ["landmarks_hold_calculator.proto"],
    def_java_lite_proto = False,
    def_java_proto = False,
    deps = [
        "//mediapipe/framework:calculator_options_proto",
        "//mediapipe/framework:calculator_proto",
    ],
)

cc_library(
    name = "landmarks_hold_calculator",
    srcs = ["landmarks_hold_calculator.cc"],
    hdrs = ["landmarks_hold_calculator.h"],
    alwayslink = 1,
    deps = [
        ":landmarks_hold_calculator_cc_proto",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
    ],
)

cc_library(
    name = "rect_smoothing_calculator",
    srcs = ["rect_smoothing_calculator.cc"],
    alwayslink = 1,
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/time",
        "//mediapipe/calculators/util:landmarks_smoothing_calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
        "//mediapipe/util/filtering:one_euro_filter",
    ],
)

cc_library(
    name = "udp_preprocessing_calculator",
    srcs = ["udp_preprocessing_calculator.cc"],
    hdrs = ["udp_preprocessing_calculator.h"],
    alwayslink = 1,
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
    ],
)

cc_library(
    name = "full_image_rect_calculator",
    srcs = ["full_image_rect_calculator.cc"],
    alwayslink = 1,
    deps = [
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:rect_cc_proto",
    ],
)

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

mediapipe_proto_library(
    name = "mmpose_roi_calculator_proto",
    srcs = ["mmpose_roi_calculator.proto"],
    def_java_lite_proto = False,
    def_java_proto = False,
    deps = [
        "//mediapipe/framework:calculator_options_proto",
        "//mediapipe/framework:calculator_proto",
    ],
)

cc_library(
    name = "mmpose_roi_calculator",
    srcs = ["mmpose_roi_calculator.cc"],
    visibility = ["//visibility:public"],
    deps = [
        ":mmpose_roi_calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
        "@com_google_absl//absl/log:absl_log",
    ],
    alwayslink = 1,
)

mediapipe_proto_library(
    name = "periodic_detection_trigger_calculator_proto",
    srcs = ["periodic_detection_trigger_calculator.proto"],
    def_java_lite_proto = False,
    def_java_proto = False,
    deps = [
        "//mediapipe/framework:calculator_options_proto",
        "//mediapipe/framework:calculator_proto",
    ],
)

cc_library(
    name = "periodic_detection_trigger_calculator",
    srcs = ["periodic_detection_trigger_calculator.cc"],
    hdrs = ["periodic_detection_trigger_calculator.h"],
    alwayslink = 1,
    deps = [
        ":periodic_detection_trigger_calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:status",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
    ],
)

mediapipe_proto_library(
    name = "roi_reconcile_calculator_proto",
    srcs = ["roi_reconcile_calculator.proto"],
    def_java_lite_proto = False,
    def_java_proto = False,
    deps = [
        "//mediapipe/framework:calculator_options_proto",
        "//mediapipe/framework:calculator_proto",
    ],
)

cc_library(
    name = "roi_reconcile_calculator",
    srcs = ["roi_reconcile_calculator.cc"],
    hdrs = ["roi_reconcile_calculator.h"],
    alwayslink = 1,
    deps = [
        ":roi_reconcile_calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:status",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
    ],
)
