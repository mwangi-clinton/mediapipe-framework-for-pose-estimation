# tests/calculators/BUILD

load("@rules_cc//cc:defs.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_test(
    name = "golfpose_detector_preprocessing_calculator_test",
    srcs = ["golfpose_detector_preprocessing_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/golfpose:golfpose_detector_preprocessing_calculator",
        "//custom/calculators/golfpose:letterbox_padding_info",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "golfpose_detector_postprocessing_calculator_test",
    srcs = ["golfpose_detector_postprocessing_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/golfpose:golfpose_detector_postprocessing_calculator",
        "//custom/calculators/golfpose:letterbox_padding_info",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:location_data_cc_proto",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "golfpose_detector_2cls_postprocessing_calculator_test",
    srcs = ["golfpose_detector_2cls_postprocessing_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/golfpose:golfpose_detector_2cls_postprocessing_calculator",
        "//custom/calculators/golfpose:letterbox_padding_info",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:location_data_cc_proto",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "golfpose_detection_renderer_calculator_test",
    srcs = ["golfpose_detection_renderer_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/golfpose:golfpose_detection_renderer_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:detection_cc_proto",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/formats:location_data_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "keypoint_decoding_calculator_test",
    srcs = ["keypoint_decoding_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose:keypoint_decoding_calculator",
        "//custom/calculators/pose:keypoint_utils",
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
        "//custom/calculators/pose:udp_preprocessing_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "full_image_rect_calculator_test",
    srcs = ["full_image_rect_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose:full_image_rect_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "pose_renderer_calculator_test",
    srcs = ["pose_renderer_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose:pose_renderer_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "tensors_to_simcc_landmarks_calculator_test",
    srcs = ["tensors_to_simcc_landmarks_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose_inference:tensors_to_simcc_landmarks_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "landmarks_hold_calculator_test",
    srcs = ["landmarks_hold_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose:landmarks_hold_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "dekr_heatmap_decoding_calculator_test",
    srcs = ["dekr_heatmap_decoding_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/golfpose:dekr_heatmap_decoding_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/formats:tensor",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "periodic_detection_trigger_calculator_test",
    srcs = ["periodic_detection_trigger_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose:periodic_detection_trigger_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)

cc_test(
    name = "roi_reconcile_calculator_test",
    srcs = ["roi_reconcile_calculator_test.cc"],
    linkstatic = 1,
    deps = [
        "//custom/calculators/pose:roi_reconcile_calculator",
        "//mediapipe/framework:calculator_runner",
        "//mediapipe/framework/formats:rect_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
    ],
)


