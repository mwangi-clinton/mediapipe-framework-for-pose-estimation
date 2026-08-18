# applications/pose_estimation/BUILD
#
# Build target for the pose estimation application binary.

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "pose_estimation_main",
    srcs = ["main.cc"],
    deps = [
        "//custom/calculators/pose_inference:pose_inference_calculator",
        "//custom/calculators/preprocessing:preprocessing_calculator",
        "//custom/calculators/postprocessing:postprocessing_calculator",
        "@mediapipe//mediapipe/framework:calculator_framework",
        "@mediapipe//mediapipe/framework/formats:image_frame",
        "@mediapipe//mediapipe/framework/port:file_helpers",
        "@mediapipe//mediapipe/framework/port:parse_text_proto",
        "@mediapipe//mediapipe/framework/port:status",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
    ],
)
