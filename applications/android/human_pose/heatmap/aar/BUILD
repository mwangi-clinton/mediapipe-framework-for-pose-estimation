load("//mediapipe/java/com/google/mediapipe:mediapipe_aar.bzl", "mediapipe_aar")

package(default_visibility = ["//visibility:public"])

# Reusable Android Archive (.aar) packaging libmediapipe_jni.so (with the
# 2D Heatmap pose calculators + PersonDetectionAndroidCpu), the MediaPipe Java
# framework, and pose_estimation_heatmap_android_cpu.binarypb.
mediapipe_aar(
    name = "heatmap_pose_aar",
    assets = [
        "//custom/graphs:pose_estimation_heatmap_android_cpu.binarypb",
    ] + glob(["models/*.tflite"]),
    assets_dir = "",
    calculators = [
        "//custom/graphs:pose_estimation_heatmap_android_cpu_deps",
    ],
)
