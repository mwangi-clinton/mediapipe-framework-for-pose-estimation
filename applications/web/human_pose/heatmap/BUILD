load("@emsdk//emscripten_toolchain:wasm_rules.bzl", "wasm_cc_binary")
load("@rules_cc//cc:defs.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "pose_estimation_heatmap.js",
    srcs = ["pose_estimation_heatmap_wasm.cc"],
    linkopts = [
        "-sALLOW_MEMORY_GROWTH=1",
        "-sINITIAL_MEMORY=268435456",
        "-sMAXIMUM_MEMORY=1073741824",
        "-sEXPORT_ES6=1",
        "-sMODULARIZE=1",
        "-sEXPORT_NAME=createHeatmapPoseEstimator",
        "-sENVIRONMENT=web,worker",
        "-sEXPORTED_FUNCTIONS=['_malloc','_free']",
        "-sEXPORTED_RUNTIME_METHODS=['FS','HEAPU8']",
        "--bind",
    ],
    deps = [
        "//custom/graphs:pose_estimation_heatmap_web_graph",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/port:parse_text_proto",
        "//mediapipe/framework/port:status",
    ],
)

wasm_cc_binary(
    name = "pose_estimation_heatmap_wasm",
    cc_target = ":pose_estimation_heatmap.js",
    outputs = [
        "dist/pose_estimation_heatmap.js",
        "dist/pose_estimation_heatmap.wasm",
    ],
    simd = True,
    threads = "off",
)
