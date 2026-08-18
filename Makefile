# Makefile to simplify Bazel commands for MediaPipe custom calculators

BAZEL_VERSION=7.7.0
BAZEL_CMD=USE_BAZEL_VERSION=$(BAZEL_VERSION) bazel
BAZEL_FLAGS=--define=MEDIAPIPE_DISABLE_GPU=1

.PHONY: build test clean

build:
	@echo "Building custom calculators inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //custom/calculators/...

test:
	@echo "Running tests inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) test $(BAZEL_FLAGS) //custom/tests/...

app:
	@echo "Building desktop pose estimation app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/pose_estimation:pose_estimation_app

# Default camera index
CAMERA_ID ?= 0

.PHONY: all clean run run-webcam app
run-webcam: app
	@echo "Running desktop pose estimation app using webcam $(CAMERA_ID)..."
	cd mediapipe && GLOG_logtostderr=1 bazel-bin/applications/pose_estimation/pose_estimation_app \
	--calculator_graph_config_file=custom/graphs/pose_estimation.pbtxt \
	--camera_id=$(CAMERA_ID)

clean:
	cd mediapipe && $(BAZEL_CMD) clean
