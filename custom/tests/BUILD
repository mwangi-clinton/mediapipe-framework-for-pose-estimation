# custom/tests/BUILD

load("@rules_cc//cc:defs.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_test(
    name = "keypoint_decoding_calculator_test",
    srcs = ["keypoint_decoding_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/postprocessing:keypoint_decoding_calculator",
        "//custom/calculators/postprocessing:keypoint_utils",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "udp_preprocessing_calculator_test",
    srcs = ["udp_preprocessing_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/preprocessing:udp_preprocessing_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)
