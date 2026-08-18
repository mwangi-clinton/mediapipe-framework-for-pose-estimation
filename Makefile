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

clean:
	cd mediapipe && $(BAZEL_CMD) clean
