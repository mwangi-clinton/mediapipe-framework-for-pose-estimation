load("//mediapipe/java/com/google/mediapipe:mediapipe_aar.bzl", "mediapipe_aar")

package(default_visibility = ["//visibility:public"])

# Reusable Android Archive (.aar) packaging libmediapipe_jni.so (with all
# custom RTMCC pose calculators + PersonDetectionAndroidCpu), the MediaPipe
# Java framework, and the compiled Android CPU binary graph.
#
# Place pose_detection.tflite and efficientnet_rtmcc_pose_f32.tflite in your
# Android app's src/main/assets/ (or in ./models/ before building to embed them
# directly into the AAR).
mediapipe_aar(
    name = "rtmcc_pose_aar",
    assets = [
        "//custom/graphs:pose_estimation_rtmcc_android_cpu.binarypb",
    ] + glob(["models/*.tflite"]),
    assets_dir = "",
    calculators = [
        "//custom/graphs:pose_estimation_rtmcc_android_cpu_deps",
    ],
)
