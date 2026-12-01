load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "libmediapipe_jni.so",
    linkshared = 1,
    linkstatic = 1,
    deps = [
        "//custom/graphs:pose_estimation_rtmcc_android_cpu_deps",
        "//mediapipe/java/com/google/mediapipe/framework/jni:mediapipe_framework_jni",
    ],
)

cc_library(
    name = "mediapipe_jni_lib",
    srcs = [":libmediapipe_jni.so"],
    alwayslink = 1,
)

# Standalone Android APK running the real-time RTMCC top-down pose pipeline
# on the device camera via MediaPipe FrameProcessor + CameraX.
#
# Copy pose_detection.tflite and efficientnet_rtmcc_pose_f32.tflite into
# applications/android/human_pose/rtmcc/app/models/ before building (handled
# automatically by `make build-android-rtmcc-apk`).
android_binary(
    name = "rtmcc_pose_app",
    srcs = glob(["*.java"]),
    assets = [
        "//custom/graphs:pose_estimation_rtmcc_android_cpu.binarypb",
    ] + glob(["models/*.tflite"]),
    assets_dir = "",
    manifest = "//mediapipe/examples/android/src/java/com/google/mediapipe/apps/basic:AndroidManifest.xml",
    manifest_values = {
        "applicationId": "com.dsail.mediapipe.rtmccpose",
        "appName": "RTMCC Pose Estimation",
        "mainActivity": "com.dsail.mediapipe.rtmccpose.MainActivity",
        "cameraFacingFront": "False",
        "binaryGraphName": "pose_estimation_rtmcc_android_cpu.binarypb",
        "inputVideoStreamName": "input_video",
        "outputVideoStreamName": "output_video",
        "flipFramesVertically": "True",
        "converterNumBuffers": "3",
    },
    deps = [
        ":mediapipe_jni_lib",
        "//mediapipe/examples/android/src/java/com/google/mediapipe/apps/basic:basic_lib",
        "//mediapipe/framework/formats:landmark_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework",
        "//third_party:libc++_shared_lib",
        "@com_google_protobuf//:protobuf_javalite",
    ],
)
