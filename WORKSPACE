workspace(name = "pose_estimation_pipeline")

# ---------------------------------------------------------------------------
# MediaPipe upstream (tracked as a git submodule at //mediapipe)
# ---------------------------------------------------------------------------
# MediaPipe's own WORKSPACE loads all required dependencies (Bazel, Abseil,
# OpenCV, TensorFlow, etc.).  We load it via a local_repository reference so
# that targets inside mediapipe/ are addressable as @mediapipe//<path>.
#
# To initialise the submodule after cloning this repo:
#   git submodule update --init --recursive
# ---------------------------------------------------------------------------

local_repository(
    name = "mediapipe",
    path = "mediapipe",
)

# Load MediaPipe workspace dependencies so they are available to our targets.
load("@mediapipe//mediapipe/framework/tool:mediapipe_graph.bzl", "mediapipe_simple_subgraph")
