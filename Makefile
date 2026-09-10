# Desktop (native, Bazel):
#   make run-webcam       build + run the native C++ pipeline with webcam
#
# Browser (WebAssembly):
#   make build-wasm       (re)compile applications/web/wasm/keypoint_decoder.cpp → .wasm
#   make run-web          serve the browser demo at http://localhost:8080
#   make run-web-lan      serve on all interfaces (LAN access, port 8080)

SHELL := /bin/bash

BAZEL_VERSION=7.7.0
BAZEL_CMD=USE_BAZEL_VERSION=$(BAZEL_VERSION) bazel
BAZEL_FLAGS=--define=MEDIAPIPE_DISABLE_GPU=1

# Desktop (native, Bazel):
#   make run-webcam       build + run the native C++ pipeline with webcam
#
# Browser (WebAssembly):
#   make build-wasm       (re)compile applications/web/wasm/keypoint_decoder.cpp → .wasm
#   make run-web          serve the browser demo at http://localhost:8080
#   make run-web-lan      serve on all interfaces (LAN access, port 8080)

.PHONY: build test test-calculators test-model convert-detector convert-pose app run-webcam clean

build:
	@echo "Building custom calculators inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //custom/calculators/...

test-calculators:
	@echo "Running calculator unit tests inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) test $(BAZEL_FLAGS) //tests/calculators/...

test-model:
	@if [ -z "$(VENV)" ]; then \
		read -p "Enter path to python virtual environment (e.g. ~/main-venv): " VENV_PATH; \
	else \
		VENV_PATH="$(VENV)"; \
	fi; \
	VENV_PATH=$${VENV_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$VENV_PATH/bin/activate" ]; then \
		echo "Error: Virtual environment activation script not found at $$VENV_PATH/bin/activate"; \
		exit 1; \
	fi; \
	echo "Using virtual environment: $$VENV_PATH"; \
	source "$$VENV_PATH/bin/activate" && python3 -m unittest discover -s tests/model -p "test_*.py" -v

test: test-model
	@echo "Running tests inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) test $(BAZEL_FLAGS) //tests/calculators/...

CONFIG ?= /home/clinton-mwangi/projects/open-source-projects/GolfPose/configs/mmdet/golfpose_detector_1cls_yolox_s.py
CHECKPOINT ?= /home/clinton-mwangi/model-zoo/golfpose/golfpose_detector_1cls_yolox_s.pth
OUTPUT_DETECTOR ?= models/weights/golfpose_detector_1cls_yolox_s.tflite

convert-detector:
	@if [ -z "$(VENV)" ]; then \
		read -p "Enter path to python virtual environment (e.g. ~/main-venv): " VENV_PATH; \
	else \
		VENV_PATH="$(VENV)"; \
	fi; \
	VENV_PATH=$${VENV_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$VENV_PATH/bin/activate" ]; then \
		echo "Error: Virtual environment activation script not found at $$VENV_PATH/bin/activate"; \
		exit 1; \
	fi; \
	echo "Using virtual environment: $$VENV_PATH"; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_yolox_detector_to_tflite.py \
		--config "$(CONFIG)" \
		--checkpoint "$(CHECKPOINT)" \
		--output "$(OUTPUT_DETECTOR)" \
		--validate

# YOLOX-S 2-class detector (golfer + club bboxes separately)
CONFIG_2CLS   ?= /home/clinton-mwangi/projects/open-source-projects/GolfPose/configs/mmdet/golfpose_detector_2cls_yolox_s.py
CHECKPOINT_2CLS ?= /home/clinton-mwangi/model-zoo/golfpose/golfpose_detector_2cls_yolox_s.pth
OUTPUT_DETECTOR_2CLS ?= models/weights/golfpose_detector_2cls_yolox_s.tflite

convert-detector-2cls:
	@if [ -z "$(VENV)" ]; then \
		read -p "Enter path to python virtual environment (e.g. ~/main-venv): " VENV_PATH; \
	else \
		VENV_PATH="$(VENV)"; \
	fi; \
	VENV_PATH=$${VENV_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$VENV_PATH/bin/activate" ]; then \
		echo "Error: Virtual environment not found at $$VENV_PATH/bin/activate"; \
		exit 1; \
	fi; \
	echo "Using virtual environment: $$VENV_PATH"; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_yolox_detector_to_tflite.py \
		--config "$(CONFIG_2CLS)" \
		--checkpoint "$(CHECKPOINT_2CLS)" \
		--output "$(OUTPUT_DETECTOR_2CLS)" \
		--validate

INPUT_POSE ?= models/weights/efficientnet_b0.pth
OUTPUT_POSE ?= models/weights/efficientnet_b0.tflite
HEIGHT ?= 256
WIDTH ?= 192

convert-pose:
	@if [ -z "$(VENV)" ]; then \
		read -p "Enter path to python virtual environment (e.g. ~/main-venv): " VENV_PATH; \
	else \
		VENV_PATH="$(VENV)"; \
	fi; \
	VENV_PATH=$${VENV_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$VENV_PATH/bin/activate" ]; then \
		echo "Error: Virtual environment activation script not found at $$VENV_PATH/bin/activate"; \
		exit 1; \
	fi; \
	echo "Using virtual environment: $$VENV_PATH"; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_to_tflite.py \
		--input "$(INPUT_POSE)" \
		--output "$(OUTPUT_POSE)" \
		--height $(HEIGHT) --width $(WIDTH) \
		--validate

app:
	@echo "Building desktop pose estimation app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/desktop/pose_estimation:pose_estimation_app

CAMERA_ID ?= 0

run-webcam: app
	@echo "Running desktop pose estimation app using webcam $(CAMERA_ID)..."
	cd mediapipe && GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
	--calculator_graph_config_file=custom/graphs/human_pose/pose_estimation.pbtxt \
	--camera_id=$(CAMERA_ID)

clean:
	cd mediapipe && $(BAZEL_CMD) clean

.PHONY: app-golfpose-detect run-golfpose-detect-webcam run-golfpose-detect-video

app-golfpose-detect:
	@echo "Building desktop GolfPose detection app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/desktop/golfpose_detection:golfpose_detection_app

SCORE_THR ?= 0.001
run-golfpose-detect-webcam: app-golfpose-detect
	@echo "Running GolfPose detection app using webcam $(CAMERA_ID) (score threshold $(SCORE_THR))..."
	cd mediapipe && GLOG_logtostderr=1 bazel-bin/applications/desktop/golfpose_detection/golfpose_detection_app \
	--calculator_graph_config_file=custom/graphs/golfpose/golfpose_detection.pbtxt \
	--camera_id=$(CAMERA_ID) \
	--score_threshold=$(SCORE_THR)

VIDEO ?= ""
run-golfpose-detect-video: app-golfpose-detect
	@echo "Running GolfPose detection app on video $(VIDEO) (score threshold $(SCORE_THR))..."
	cd mediapipe && GLOG_logtostderr=1 bazel-bin/applications/desktop/golfpose_detection/golfpose_detection_app \
	--calculator_graph_config_file=custom/graphs/golfpose/golfpose_detection.pbtxt \
	--input_video_path=$(VIDEO) \
	--score_threshold=$(SCORE_THR)

.PHONY: build-wasm run-web run-web-lan

# Compile the keypoint decoder C++ → WebAssembly using Emscripten.
# The output (applications/web/wasm/keypoint_decoder.js) embeds the .wasm binary as
# base64 so only a single JS file needs to be served.
build-wasm:
	@echo "Compiling keypoint_decoder.cpp → WebAssembly with Emscripten..."
	bash scripts/build_web_wasm.sh

# Serve the browser demo on localhost.
# Opens at http://localhost:8080/applications/web/index.html — allow camera access.
WEB_PORT ?= 8080
run-web:
	@echo "Starting web server at http://localhost:$(WEB_PORT)/applications/web/index.html"
	@echo "Open that URL in Chrome or Firefox and allow camera access."
	python3 applications/web/server.py $(WEB_PORT)

# Same, but bind to 0.0.0.0 so other devices on the LAN can connect.
run-web-lan:
	@echo "Starting web server on all interfaces at port $(WEB_PORT)"
	@echo "Access from other devices via your machine's local IP."
	python3 applications/web/server.py $(WEB_PORT) 0.0.0.0
