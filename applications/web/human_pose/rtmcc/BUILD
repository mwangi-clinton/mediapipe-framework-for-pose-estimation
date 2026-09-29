load("@rules_cc//cc:defs.bzl", "cc_binary")

cc_binary(
    name = "rtmcc_wasm",
    srcs = ["pose_wasm.cc"],
    linkopts = [
        "-sALLOW_MEMORY_GROWTH=1",
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sWASM_BIGINT=1",
        "--bind",
    ],
    deps = [
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/formats:landmark_cc_proto",
        "//mediapipe/framework/port:parse_text_proto",
        "//mediapipe/framework/port:status",
        
        # Custom calculators
        "//custom/calculators/pose_inference:tensors_to_simcc_landmarks_calculator",
        "//custom/calculators/pose:landmarks_hold_calculator",
        "//custom/calculators/pose:mmpose_roi_calculator",
        
        # Subgraph deps
        "//custom/graphs:person_detection_cpu_subgraph",
        
        # Core MediaPipe calculators required by the graph
        "//mediapipe/calculators/core:flow_limiter_calculator",
        "//mediapipe/calculators/core:merge_calculator",
        "//mediapipe/calculators/image:image_properties_calculator",
        "//mediapipe/calculators/core:previous_loopback_calculator",
        "//mediapipe/calculators/core:packet_presence_calculator",
        "//mediapipe/calculators/core:gate_calculator",
        "//mediapipe/calculators/core:split_vector_calculator",
        "//mediapipe/calculators/util:alignment_points_to_rects_calculator",
        "//mediapipe/calculators/util:landmark_projection_calculator",
        "//mediapipe/calculators/util:visibility_smoothing_calculator",
        "//mediapipe/calculators/util:landmarks_smoothing_calculator",
        "//mediapipe/calculators/tensor:image_to_tensor_calculator",
        "//mediapipe/calculators/tensor:inference_calculator",
    ],
)
