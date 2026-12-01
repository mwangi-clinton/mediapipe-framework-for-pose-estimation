# custom/calculators/pose_inference/BUILD

load("@rules_cc//cc:defs.bzl", "cc_library")
load(
    "//mediapipe/framework/tool:mediapipe_proto.bzl",
    "mediapipe_proto_library",
)

package(default_visibility = ["//visibility:public"])

mediapipe_proto_library(
    name = "tensors_to_simcc_landmarks_calculator_proto",
    srcs = ["tensors_to_simcc_landmarks_calculator.proto"],
    def_java_lite_proto = False,
    def_java_proto = False,
    deps = [
        "//mediapipe/framework:calculator_options_proto",
        "//mediapipe/framework:calculator_proto",
    ],
)

cc_library(
    name = "tensors_to_simcc_landmarks_calculator",
    srcs = ["tensors_to_simcc_landmarks_calculator.cc"],
    hdrs = ["tensors_to_simcc_landmarks_calculator.h"],
    alwayslink = 1,
    deps = [
        ":tensors_to_simcc_landmarks_calculator_cc_proto",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
    ],
)

mediapipe_proto_library(
    name = "tensors_to_heatmap_landmarks_calculator_proto",
    srcs = ["tensors_to_heatmap_landmarks_calculator.proto"],
    def_java_lite_proto = False,
    def_java_proto = False,
    deps = [
        "//mediapipe/framework:calculator_options_proto",
        "//mediapipe/framework:calculator_proto",
    ],
)

cc_library(
    name = "tensors_to_heatmap_landmarks_calculator",
    srcs = ["tensors_to_heatmap_landmarks_calculator.cc"],
    hdrs = ["tensors_to_heatmap_landmarks_calculator.h"],
    alwayslink = 1,
    deps = [
        ":tensors_to_heatmap_landmarks_calculator_cc_proto",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/port:status",
    ],
)
