SHELL := /bin/bash

BAZEL_VERSION ?= 7.7.0
# Only pass JAVA_HOME to Bazel if it actually points to a JDK (has javac);
# passing a JRE triggers "WARNING: Ignoring JAVA_HOME, because it must point to a JDK, not a JRE."
JAVA_HOME    ?= /usr/lib/jvm/default-java
JAVA_ENV     := $(if $(wildcard $(JAVA_HOME)/bin/javac),JAVA_HOME=$(JAVA_HOME),)
BAZEL_CMD     := USE_BAZEL_VERSION=$(BAZEL_VERSION) $(JAVA_ENV) bazel
# Enable native SIMD (AVX2 + FMA) and full optimization.
# The Ryzen 7 PRO 4750U supports AVX2 and FMA; without these flags XNNPack
# runs scalar fallbacks that are ~2× slower than vectorized SIMD paths.
# -c opt additionally defines NDEBUG, stripping DCHECKs and debug logging
# from the per-frame calculator hot paths.
BAZEL_FLAGS   := -c opt \
                 --define=MEDIAPIPE_DISABLE_GPU=1 \
                 --copt=-mavx2 \
                 --copt=-mfma \
                 --copt=-O3

.PHONY: help \
        convert-detector convert-detector-2cls convert-pose \
        convert-dekr-person convert-dekr-club convert-dekr-all \
        convert-rtmpose convert-cakd-heatmap \
        build app app-golfpose-detect app-golfpose-bu \
        build-wasm build-wasm-rtmcc build-wasm-heatmap package-release \
        build-android-rtmcc-aar build-android-rtmcc-apk \
        build-android-heatmap-aar build-android-heatmap-apk \
        run-webcam run-rtmcc-webcam run-rtmcc-video \
        run-heatmap-webcam run-heatmap-video \
        run-golfpose-detect-webcam run-golfpose-detect-video \
        run-golfpose-bu-webcam run-golfpose-bu-video \
        run-rtmcc-web run-rtmcc-web-lan \
        run-heatmap-web run-heatmap-web-lan clean \
        test test-model test-calculators

help:
	@echo "GolfPose MediaPipe Framework — Available Targets:"
	@echo ""
	@echo "1. Model Conversion:"
	@echo "  make convert-detector       Convert GolfPose 1-class YOLOX-S detector to TFLite"
	@echo "  make convert-detector-2cls  Convert GolfPose 2-class YOLOX-S detector to TFLite"
	@echo "  make convert-pose           Convert top-down EfficientNet pose model to TFLite"
	@echo "  make convert-cakd-heatmap   Convert distilled CAKD CustomLargeCNN+CoordAtt heatmap model to TFLite"
	@echo "  make convert-rtmpose        Convert RTMPose top-down model (256x192) to TFLite"
	@echo "  make convert-dekr-person    Convert bottom-up DEKR person model (17 kpts) to TFLite"
	@echo "  make convert-dekr-club      Convert bottom-up DEKR club model (5 kpts) to TFLite"
	@echo "  make convert-dekr-all       Convert all DEKR models in sequence"
	@echo ""
	@echo "2. Build Targets:"
	@echo "  make build                  Build custom calculators inside MediaPipe submodule"
	@echo "  make app                    Build native C++ human pose estimation desktop app"
	@echo "  make app-golfpose-detect    Build native C++ GolfPose detection desktop app"
	@echo "  make app-golfpose-bu        Build native C++ GolfPose bottom-up (DEKR) desktop app"
	@echo "  make build-wasm-rtmcc       Build WebAssembly (SIMD) RTMCC Pose Web App"
	@echo "  make build-wasm-heatmap     Build WebAssembly (SIMD) 2D Heatmap Pose Web App"
	@echo "  make build-android-rtmcc-aar   Build Android AAR for RTMCC Pose (arm64-v8a)"
	@echo "  make build-android-rtmcc-apk   Build Android APK for RTMCC Pose (arm64-v8a)"
	@echo "  make build-android-heatmap-aar Build Android AAR for 2D Heatmap Pose (arm64-v8a)"
	@echo "  make build-android-heatmap-apk Build Android APK for 2D Heatmap Pose (arm64-v8a)"
	@echo ""
	@echo "3. Run / Demo Targets:"
	@echo "  make run-webcam             Run pose estimation demo on webcam"
	@echo "  make run-rtmcc-webcam       Run SimCC/RTMCC top-down pose demo on webcam"
	@echo "  make run-rtmcc-video        Run SimCC/RTMCC top-down pose demo on video (VIDEO)"
	@echo "  make run-heatmap-webcam     Run 2D Heatmap pose demo on webcam (HEATMAP_QUANT=fp16|fp32|int8)"
	@echo "  make run-heatmap-video      Run 2D Heatmap pose demo on video (VIDEO, HEATMAP_QUANT=fp16|fp32|int8)"
	@echo "  make run-golfpose-detect-webcam  Run GolfPose detection demo on webcam"
	@echo "  make run-golfpose-detect-video   Run GolfPose detection demo on video"
	@echo "  make run-golfpose-bu-webcam  Run GolfPose bottom-up demo on webcam (CAMERA_ID)"
	@echo "  make run-golfpose-bu-video   Run GolfPose bottom-up demo on video (VIDEO)"
	@echo "  make run-rtmcc-web          Serve RTMCC Pose Web App locally"
	@echo "  make run-rtmcc-web-lan      Serve RTMCC Pose Web App on LAN"
	@echo "  make run-heatmap-web        Serve 2D Heatmap Pose Web App locally"
	@echo "  make run-heatmap-web-lan    Serve 2D Heatmap Pose Web App on LAN"
	@echo "  make clean                  Clean Bazel build artifacts"
	@echo ""
	@echo "4. Test Targets:"
	@echo "  make test                   Run all tests (model tests + calculator unit tests)"
	@echo "  make test-model             Run converted TFLite model verification tests"
	@echo "  make test-calculators       Run MediaPipe C++ calculator unit tests"
	@echo ""


VENV ?= $(VIRTUAL_ENV)

define CHECK_VENV
	@if [ -z "$(VENV)" ]; then \
		read -p "Enter path to python virtual environment (e.g. ~/main-venv): " VENV_PATH; \
	else \
		VENV_PATH="$(VENV)"; \
	fi; \
	VENV_PATH=$${VENV_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$VENV_PATH/bin/activate" ]; then \
		echo "Error: Python virtual environment not found at '$$VENV_PATH/bin/activate'"; \
		echo "Please provide a valid virtual environment with VENV=/path/to/venv"; \
		exit 1; \
	fi
endef


GOLFPOSE_DIR ?=
MODEL_ZOO    ?=
OUTPUT_DIR   ?= models/weights

#YOLOX 1-class detector
CONFIG          ?= $(if $(GOLFPOSE_DIR),$(GOLFPOSE_DIR)/configs/mmdet/golfpose_detector_1cls_yolox_s.py,)
CHECKPOINT      ?= $(if $(MODEL_ZOO),$(MODEL_ZOO)/golfpose_detector_1cls_yolox_s.pth,)
OUTPUT_DETECTOR ?= $(OUTPUT_DIR)/golfpose_detector_1cls_yolox_s.tflite

convert-detector:
	$(CHECK_VENV); \
	CONFIG_PATH="$(CONFIG)"; \
	if [ -z "$$CONFIG_PATH" ] || [ ! -f "$$CONFIG_PATH" ]; then \
		read -p "Enter path to detector config (.py): " CONFIG_PATH; \
		CONFIG_PATH=$${CONFIG_PATH/#\~/$${HOME}}; \
	fi; \
	if [ -z "$$CONFIG_PATH" ] || [ ! -f "$$CONFIG_PATH" ]; then \
		echo "Error: GolfPose detector config not found at '$$CONFIG_PATH'."; \
		echo "Please clone the GolfPose repository and specify its path:"; \
		echo "  make convert-detector GOLFPOSE_DIR=/path/to/GolfPose"; \
		exit 1; \
	fi; \
	CKPT_PATH="$(CHECKPOINT)"; \
	if [ -z "$$CKPT_PATH" ]; then \
		read -p "Enter path to folder containing GolfPose models (e.g. ~/model-zoo/golfpose): " ZOO_PATH; \
		ZOO_PATH=$${ZOO_PATH/#\~/$${HOME}}; \
		CKPT_PATH="$$ZOO_PATH/golfpose_detector_1cls_yolox_s.pth"; \
	fi; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: Detector checkpoint not found at '$$CKPT_PATH'."; \
		echo "Please download the model from the GolfPose repository and provide it:"; \
		echo "  make convert-detector CHECKPOINT=/path/to/golfpose_detector_1cls_yolox_s.pth"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_DETECTOR)); \
	echo "Converting GolfPose 1-class YOLOX detector → $(OUTPUT_DETECTOR)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_yolox_detector_to_tflite.py \
		--config "$$CONFIG_PATH" \
		--checkpoint "$$CKPT_PATH" \
		--output "$(OUTPUT_DETECTOR)" \
		--validate

#YOLOX 2-class detector (golfer + club)
CONFIG_2CLS          ?= $(if $(GOLFPOSE_DIR),$(GOLFPOSE_DIR)/configs/mmdet/golfpose_detector_2cls_yolox_s.py,)
CHECKPOINT_2CLS      ?= $(if $(MODEL_ZOO),$(MODEL_ZOO)/golfpose_detector_2cls_yolox_s.pth,)
OUTPUT_DETECTOR_2CLS ?= $(OUTPUT_DIR)/golfpose_detector_2cls_yolox_s.tflite

convert-detector-2cls:
	$(CHECK_VENV); \
	CONFIG_PATH="$(CONFIG_2CLS)"; \
	if [ -z "$$CONFIG_PATH" ] || [ ! -f "$$CONFIG_PATH" ]; then \
		read -p "Enter path to 2-class detector config (.py): " CONFIG_PATH; \
		CONFIG_PATH=$${CONFIG_PATH/#\~/$${HOME}}; \
	fi; \
	if [ -z "$$CONFIG_PATH" ] || [ ! -f "$$CONFIG_PATH" ]; then \
		echo "Error: GolfPose 2-class detector config not found at '$$CONFIG_PATH'."; \
		echo "Please clone the GolfPose repository and specify its path:"; \
		echo "  make convert-detector-2cls GOLFPOSE_DIR=/path/to/GolfPose"; \
		exit 1; \
	fi; \
	CKPT_PATH="$(CHECKPOINT_2CLS)"; \
	if [ -z "$$CKPT_PATH" ]; then \
		read -p "Enter path to folder containing GolfPose models (e.g. ~/model-zoo/golfpose): " ZOO_PATH; \
		ZOO_PATH=$${ZOO_PATH/#\~/$${HOME}}; \
		CKPT_PATH="$$ZOO_PATH/golfpose_detector_2cls_yolox_s.pth"; \
	fi; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: 2-class detector checkpoint not found at '$$CKPT_PATH'."; \
		echo "Please download the model from the GolfPose repository and provide it:"; \
		echo "  make convert-detector-2cls CHECKPOINT_2CLS=/path/to/golfpose_detector_2cls_yolox_s.pth"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_DETECTOR_2CLS)); \
	echo "Converting GolfPose 2-class YOLOX detector → $(OUTPUT_DETECTOR_2CLS)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_yolox_detector_to_tflite.py \
		--config "$$CONFIG_PATH" \
		--checkpoint "$$CKPT_PATH" \
		--output "$(OUTPUT_DETECTOR_2CLS)" \
		--validate

#Top-Down EfficientNet Pose
INPUT_POSE  ?= $(if $(MODEL_ZOO),$(MODEL_ZOO)/efficientnet_b0.pth,$(OUTPUT_DIR)/efficientnet_b0.pth)
OUTPUT_POSE ?= $(OUTPUT_DIR)/efficientnet_b0.tflite
HEIGHT      ?= 256
WIDTH       ?= 192

convert-pose:
	$(CHECK_VENV); \
	INPUT_PATH="$(INPUT_POSE)"; \
	if [ -z "$$INPUT_PATH" ]; then \
		read -p "Enter path to folder containing GolfPose models (e.g. ~/model-zoo/golfpose): " ZOO_PATH; \
		ZOO_PATH=$${ZOO_PATH/#\~/$${HOME}}; \
		INPUT_PATH="$$ZOO_PATH/efficientnet_b0.pth"; \
	fi; \
	INPUT_PATH=$${INPUT_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$INPUT_PATH" ]; then \
		echo "Error: Pose model checkpoint not found at '$$INPUT_PATH'."; \
		echo "Please download the model from the GolfPose repository and provide it:"; \
		echo "  make convert-pose INPUT_POSE=/path/to/efficientnet_b0.pth"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_POSE)); \
	echo "Converting EfficientNet pose model → $(OUTPUT_POSE)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_to_tflite.py \
		--input "$$INPUT_PATH" \
		--output "$(OUTPUT_POSE)" \
		--height $(HEIGHT) --width $(WIDTH) \
		--validate

#Bottom-Up DEKR models
CHECKPOINT_PERSON  ?= $(if $(MODEL_ZOO),$(MODEL_ZOO)/golfpose_person_dekr.pth,)
CHECKPOINT_CLUB    ?= $(if $(MODEL_ZOO),$(MODEL_ZOO)/golfpose_club_dekr.pth,)
OUTPUT_PERSON_DEKR ?= $(OUTPUT_DIR)/golfpose_person_dekr.tflite
OUTPUT_CLUB_DEKR   ?= $(OUTPUT_DIR)/golfpose_club_dekr.tflite
QUANT_DEKR         ?= none

# Convert DEKR person model (17 keypoints, 640×640 input)
convert-dekr-person:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_PERSON)"; \
	if [ -z "$$CKPT_PATH" ]; then \
		read -p "Enter path to folder containing GolfPose models (e.g. ~/model-zoo/golfpose): " ZOO_PATH; \
		ZOO_PATH=$${ZOO_PATH/#\~/$${HOME}}; \
		CKPT_PATH="$$ZOO_PATH/golfpose_person_dekr.pth"; \
	fi; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: DEKR person checkpoint not found at '$$CKPT_PATH'."; \
		echo "Please download the model from the GolfPose repository and provide its path:"; \
		echo "  make convert-dekr-person CHECKPOINT_PERSON=/path/to/golfpose_person_dekr.pth"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_PERSON_DEKR)); \
	echo "Converting DEKR person model → $(OUTPUT_PERSON_DEKR)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_dekr_to_tflite.py \
		--checkpoint "$$CKPT_PATH" \
		--output     "$(OUTPUT_PERSON_DEKR)" \
		--quantization $(QUANT_DEKR) \
		--validate

# Convert DEKR club model (5 keypoints, 640×640 input)
convert-dekr-club:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_CLUB)"; \
	if [ -z "$$CKPT_PATH" ]; then \
		read -p "Enter path to folder containing GolfPose models (e.g. ~/model-zoo/golfpose): " ZOO_PATH; \
		ZOO_PATH=$${ZOO_PATH/#\~/$${HOME}}; \
		CKPT_PATH="$$ZOO_PATH/golfpose_club_dekr.pth"; \
	fi; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: DEKR club checkpoint not found at '$$CKPT_PATH'."; \
		echo "Please download the model from the GolfPose repository and provide its path:"; \
		echo "  make convert-dekr-club CHECKPOINT_CLUB=/path/to/golfpose_club_dekr.pth"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_CLUB_DEKR)); \
	echo "Converting DEKR club model → $(OUTPUT_CLUB_DEKR)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_dekr_to_tflite.py \
		--checkpoint "$$CKPT_PATH" \
		--output     "$(OUTPUT_CLUB_DEKR)" \
		--quantization $(QUANT_DEKR) \
		--validate

# Convert both DEKR models in sequence
convert-dekr-all:
	$(CHECK_VENV); \
	if [ -n "$(MODEL_ZOO)" ]; then \
		ZOO_PATH="$(MODEL_ZOO)"; \
	else \
		read -p "Enter path to folder containing GolfPose models (e.g. ~/model-zoo/golfpose): " ZOO_PATH; \
	fi; \
	ZOO_PATH=$${ZOO_PATH/#\~/$${HOME}}; \
	CKPT_PERSON="$(CHECKPOINT_PERSON)"; \
	if [ -z "$$CKPT_PERSON" ]; then CKPT_PERSON="$$ZOO_PATH/golfpose_person_dekr.pth"; fi; \
	CKPT_PERSON=$${CKPT_PERSON/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PERSON" ]; then \
		echo "Error: DEKR person checkpoint not found at '$$CKPT_PERSON'."; \
		echo "Please download the models from the GolfPose repository."; \
		exit 1; \
	fi; \
	CKPT_CLUB="$(CHECKPOINT_CLUB)"; \
	if [ -z "$$CKPT_CLUB" ]; then CKPT_CLUB="$$ZOO_PATH/golfpose_club_dekr.pth"; fi; \
	CKPT_CLUB=$${CKPT_CLUB/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_CLUB" ]; then \
		echo "Error: DEKR club checkpoint not found at '$$CKPT_CLUB'."; \
		echo "Please download the models from the GolfPose repository."; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_PERSON_DEKR)) $(dir $(OUTPUT_CLUB_DEKR)); \
	echo "Converting DEKR person model → $(OUTPUT_PERSON_DEKR)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_dekr_to_tflite.py \
		--checkpoint "$$CKPT_PERSON" \
		--output     "$(OUTPUT_PERSON_DEKR)" \
		--quantization $(QUANT_DEKR) \
		--validate && \
	echo "Converting DEKR club model → $(OUTPUT_CLUB_DEKR)..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_dekr_to_tflite.py \
		--checkpoint "$$CKPT_CLUB" \
		--output     "$(OUTPUT_CLUB_DEKR)" \
		--quantization $(QUANT_DEKR) \
		--validate && \
	echo "Both DEKR models converted successfully:" && \
	echo "  Person: $(OUTPUT_PERSON_DEKR)" && \
	echo "  Club:   $(OUTPUT_CLUB_DEKR)"


# CAKD distilled CustomLargeCNN + CoordAttention + HeatmapHead (256x192)
CAKD_DIR               ?= $(HOME)/projects/dsail-projects/cross-architecture-knowledge-distillation
CONFIG_CAKD_HEATMAP    ?= $(CAKD_DIR)/configs/body_2d_keypoint/topdown_heatmap/coco/custom_cnn/custom_large_cnn_coordatt_heatmap_coco_256x192.py
CHECKPOINT_CAKD        ?= $(OUTPUT_DIR)/custom_large_cnn_coordatt_heatmap.pth
QUANT_CAKD             ?= fp16
OUTPUT_CAKD_HEATMAP    ?= models/tflite/custom_large_cnn_coordatt_heatmap_$(QUANT_CAKD).tflite

convert-cakd-heatmap:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_CAKD)"; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	CFG_PATH="$(CONFIG_CAKD_HEATMAP)"; \
	CFG_PATH=$${CFG_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: CAKD checkpoint not found at '$$CKPT_PATH'."; \
		exit 1; \
	fi; \
	if [ ! -f "$$CFG_PATH" ]; then \
		echo "Error: CAKD config not found at '$$CFG_PATH'."; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_CAKD_HEATMAP)); \
	echo "Converting CAKD CustomLargeCNN+CoordAtt heatmap model -> $(OUTPUT_CAKD_HEATMAP) (quantization: $(QUANT_CAKD))..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_heatmap_to_tflite.py \
		--config "$$CFG_PATH" \
		--checkpoint "$$CKPT_PATH" \
		--output "$(OUTPUT_CAKD_HEATMAP)" \
		--height 256 --width 192 \
		--quantization $(QUANT_CAKD) \
		--cakd-dir "$(CAKD_DIR)" \
		--validate

#RTMPose top-down model
# Default points at the trained RTMPose-tiny 256x192 checkpoint in the model-zoo.
# Override any of the variables on the command line, e.g.:
#   make convert-rtmpose \
#       CHECKPOINT_RTMPOSE=~/model-zoo/golfpose/.../best_coco_AP_epoch_180.pth \
#       OUTPUT_RTMPOSE=models/weights/golfpose_rtmpose_t_256x192.tflite \
#       QUANT_RTMPOSE=fp16
CHECKPOINT_RTMPOSE ?= $(HOME)/model-zoo/golfpose/golfpose_trained/rtmpose_t_256x192/best_coco_AP_epoch_180.pth
OUTPUT_RTMPOSE     ?= $(OUTPUT_DIR)/golfpose_rtmpose_t_256x192.tflite
QUANT_RTMPOSE      ?= none

convert-rtmpose:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_RTMPOSE)"; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: RTMPose checkpoint not found at '$$CKPT_PATH'."; \
		echo "Specify the correct path with:"; \
		echo "  make convert-rtmpose CHECKPOINT_RTMPOSE=/path/to/best_coco_AP_epoch_N.pth"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_RTMPOSE)); \
	echo "Converting RTMPose model -> $(OUTPUT_RTMPOSE) (quantization: $(QUANT_RTMPOSE))..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_rtmpose_to_tflite.py \
		--checkpoint "$$CKPT_PATH" \
		--output     "$(OUTPUT_RTMPOSE)" \
		--quantization $(QUANT_RTMPOSE) \
		--input-size 256 192 \
		--validate

# ── RTMDet Nano detector: INT8/FP16 re-quantization ──────────────────────────
# The default golfpose_detector_rtmdet_nano.tflite is FP32 (9.96 MB).
# INT8 dynamic quantization gives ~2× faster inference with minimal accuracy
# loss and reduces the model to ~2.5 MB.
#
# Usage (requires original .pth + config):
#   make convert-rtmdet-nano-int8 \
#       CHECKPOINT_RTMDET=~/model-zoo/golfpose/golfpose_detector_rtmdet_nano.pth \
#       CONFIG_RTMDET=~/GolfPose/configs/mmdet/golfpose_detector_rtmdet_nano.py
#
# Or FP16 (50% size, ~1.3× speedup):
#   make convert-rtmdet-nano-fp16 ...
CHECKPOINT_RTMDET ?= $(HOME)/model-zoo/golfpose/golfpose_detector_rtmdet_nano.pth
CONFIG_RTMDET     ?= $(HOME)/GolfPose/configs/mmdet/golfpose_detector_rtmdet_nano.py
OUTPUT_RTMDET_INT8 ?= $(OUTPUT_DIR)/golfpose_detector_rtmdet_nano_int8.tflite
OUTPUT_RTMDET_FP16 ?= $(OUTPUT_DIR)/golfpose_detector_rtmdet_nano_fp16.tflite
OUTPUT_RTMDET_FP32 ?= $(OUTPUT_DIR)/golfpose_detector_rtmdet_nano.tflite

convert-rtmdet-nano-fp32:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_RTMDET)"; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	CFG_PATH="$(CONFIG_RTMDET)"; \
	CFG_PATH=$${CFG_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: RTMDet nano checkpoint not found at '$$CKPT_PATH'."; \
		echo "  make convert-rtmdet-nano-fp32 CHECKPOINT_RTMDET=/path/to/nano.pth CONFIG_RTMDET=/path/to/config.py"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_RTMDET_FP32)); \
	echo "Converting RTMDet nano → FP32 ($(OUTPUT_RTMDET_FP32))..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_rtmdet_detector_to_tflite.py \
		--config  "$$CFG_PATH" \
		--checkpoint "$$CKPT_PATH" \
		--output  "$(OUTPUT_RTMDET_FP32)" \
		--input-size 320 \
		--quantization none \
		--validate

convert-rtmdet-nano-int8:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_RTMDET)"; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	CFG_PATH="$(CONFIG_RTMDET)"; \
	CFG_PATH=$${CFG_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: RTMDet nano checkpoint not found at '$$CKPT_PATH'."; \
		echo "  make convert-rtmdet-nano-int8 CHECKPOINT_RTMDET=/path/to/nano.pth CONFIG_RTMDET=/path/to/config.py"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_RTMDET_INT8)); \
	echo "Converting RTMDet nano → INT8 ($(OUTPUT_RTMDET_INT8))..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_rtmdet_detector_to_tflite.py \
		--config  "$$CFG_PATH" \
		--checkpoint "$$CKPT_PATH" \
		--output  "$(OUTPUT_RTMDET_INT8)" \
		--input-size 320 \
		--quantization int8_dynamic \
		--validate

convert-rtmdet-nano-fp16:
	$(CHECK_VENV); \
	CKPT_PATH="$(CHECKPOINT_RTMDET)"; \
	CKPT_PATH=$${CKPT_PATH/#\~/$${HOME}}; \
	CFG_PATH="$(CONFIG_RTMDET)"; \
	CFG_PATH=$${CFG_PATH/#\~/$${HOME}}; \
	if [ ! -f "$$CKPT_PATH" ]; then \
		echo "Error: RTMDet nano checkpoint not found at '$$CKPT_PATH'."; \
		echo "  make convert-rtmdet-nano-fp16 CHECKPOINT_RTMDET=/path/to/nano.pth CONFIG_RTMDET=/path/to/config.py"; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(OUTPUT_RTMDET_FP16)); \
	echo "Converting RTMDet nano → FP16 ($(OUTPUT_RTMDET_FP16))..."; \
	source "$$VENV_PATH/bin/activate" && python3 scripts/model_conversion/convert_rtmdet_detector_to_tflite.py \
		--config  "$$CFG_PATH" \
		--checkpoint "$$CKPT_PATH" \
		--output  "$(OUTPUT_RTMDET_FP16)" \
		--input-size 320 \
		--quantization fp16 \
		--validate

ANDROID_ABI ?= arm64-v8a
ANDROID_CONFIG ?= android_arm64

build-wasm-rtmcc:
	@echo "Building RTMCC WASM module (single-threaded + WASM SIMD)..."
	cd mediapipe && $(BAZEL_CMD) build -c opt --config=wasm \
		//applications/web/human_pose/rtmcc:pose_estimation_rtmcc_wasm
	cp -f mediapipe/bazel-bin/applications/web/human_pose/rtmcc/dist/pose_estimation_rtmcc.js \
		applications/web/human_pose/rtmcc/pose_estimation_rtmcc.js
	cp -f mediapipe/bazel-bin/applications/web/human_pose/rtmcc/dist/pose_estimation_rtmcc.wasm \
		applications/web/human_pose/rtmcc/pose_estimation_rtmcc.wasm
	cp -f custom/graphs/human_pose/top_down/pose_estimation_rtmcc_web.pbtxt \
		applications/web/human_pose/rtmcc/pose_estimation_rtmcc.pbtxt
	@mkdir -p applications/web/human_pose/rtmcc/models
	@cp -f models/tflite/pose_detection.tflite applications/web/human_pose/rtmcc/models/
	@cp -f models/weights/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite applications/web/human_pose/rtmcc/models/
	@rm -f applications/web/human_pose/rtmcc/models/efficientnet_rtmcc_pose_f32.tflite
	@mkdir -p applications/web/human_pose/rtmcc/dist/sdk applications/web/human_pose/rtmcc/dist/models
	@cp -f applications/web/human_pose/rtmcc/pose_estimation_rtmcc.js \
		applications/web/human_pose/rtmcc/pose_estimation_rtmcc.wasm \
		applications/web/human_pose/rtmcc/pose_estimation_rtmcc.pbtxt \
		applications/web/human_pose/rtmcc/worker.js \
		applications/web/human_pose/rtmcc/dist/
	@cp -f applications/web/human_pose/rtmcc/sdk/pose_estimator_client.js \
		applications/web/human_pose/rtmcc/sdk/pose_estimator_client.d.ts \
		applications/web/human_pose/rtmcc/dist/sdk/
	@cp -f applications/web/human_pose/rtmcc/models/pose_detection.tflite \
		applications/web/human_pose/rtmcc/models/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite \
		applications/web/human_pose/rtmcc/dist/models/
	@echo "RTMCC WASM build copied to applications/web/human_pose/rtmcc/ and dist/"

build-wasm-heatmap:
	@echo "Building 2D Heatmap WASM module (single-threaded + WASM SIMD)..."
	cd mediapipe && $(BAZEL_CMD) build -c opt --config=wasm \
		//applications/web/human_pose/heatmap:pose_estimation_heatmap_wasm
	cp -f mediapipe/bazel-bin/applications/web/human_pose/heatmap/dist/pose_estimation_heatmap.js \
		applications/web/human_pose/heatmap/pose_estimation_heatmap.js
	cp -f mediapipe/bazel-bin/applications/web/human_pose/heatmap/dist/pose_estimation_heatmap.wasm \
		applications/web/human_pose/heatmap/pose_estimation_heatmap.wasm
	cp -f custom/graphs/human_pose/top_down/pose_estimation_heatmap_web.pbtxt \
		applications/web/human_pose/heatmap/pose_estimation_heatmap.pbtxt
	@mkdir -p applications/web/human_pose/heatmap/models
	@for f in pose_detection.tflite \
	          custom_large_cnn_coordatt_heatmap_fp16.tflite \
	          custom_large_cnn_coordatt_heatmap_fp32.tflite \
	          custom_large_cnn_coordatt_heatmap_int8.tflite; do \
		if [ -f "models/tflite/$$f" ]; then \
			cp -f "models/tflite/$$f" applications/web/human_pose/heatmap/models/; \
		fi; \
	done
	@echo "2D Heatmap WASM build copied to applications/web/human_pose/heatmap/"

build-android-heatmap-aar:
	@echo "Building 2D Heatmap Android AAR ($(ANDROID_ABI))..."
	@mkdir -p applications/android/human_pose/heatmap/aar/models
	@for f in pose_detection.tflite custom_large_cnn_coordatt_heatmap_fp16.tflite; do \
		if [ -f "models/tflite/$$f" ]; then \
			cp -f "models/tflite/$$f" applications/android/human_pose/heatmap/aar/models/; \
		fi; \
	done
	cd mediapipe && $(BAZEL_CMD) build -c opt --strip=always \
		--config=$(ANDROID_CONFIG) \
		--fat_apk_cpu=$(ANDROID_ABI) \
		//applications/android/human_pose/heatmap/aar:heatmap_pose_aar.aar
	@echo "Android AAR built at: mediapipe/bazel-bin/applications/android/human_pose/heatmap/aar/heatmap_pose_aar.aar"

build-android-heatmap-apk:
	@echo "Building 2D Heatmap Android APK ($(ANDROID_ABI))..."
	@mkdir -p applications/android/human_pose/heatmap/app/models
	@if [ ! -f models/tflite/pose_detection.tflite ] || [ ! -f models/tflite/custom_large_cnn_coordatt_heatmap_fp16.tflite ]; then \
		echo "Error: Missing models in models/tflite/ (pose_detection.tflite and custom_large_cnn_coordatt_heatmap_fp16.tflite)."; \
		exit 1; \
	fi
	cp -f models/tflite/pose_detection.tflite applications/android/human_pose/heatmap/app/models/
	cp -f models/tflite/custom_large_cnn_coordatt_heatmap_fp16.tflite applications/android/human_pose/heatmap/app/models/
	cd mediapipe && $(BAZEL_CMD) build -c opt --strip=always \
		--config=$(ANDROID_CONFIG) \
		//applications/android/human_pose/heatmap/app:heatmap_pose_app
	@echo "Android APK built at: mediapipe/bazel-bin/applications/android/human_pose/heatmap/app/heatmap_pose_app.apk"

build-android-rtmcc-aar:
	@echo "Building RTMCC Android AAR ($(ANDROID_ABI))..."
	@mkdir -p applications/android/human_pose/rtmcc/aar/models
	@if [ -f models/tflite/pose_detection.tflite ]; then \
		cp -f models/tflite/pose_detection.tflite applications/android/human_pose/rtmcc/aar/models/; \
	fi
	@if [ -f models/tflite/efficientnet_rtmcc_pose_f32.tflite ]; then \
		cp -f models/tflite/efficientnet_rtmcc_pose_f32.tflite applications/android/human_pose/rtmcc/aar/models/; \
	fi
	cd mediapipe && $(BAZEL_CMD) build -c opt --strip=always \
		--config=$(ANDROID_CONFIG) \
		--fat_apk_cpu=$(ANDROID_ABI) \
		//applications/android/human_pose/rtmcc/aar:rtmcc_pose_aar.aar
	@echo "Android AAR built at: mediapipe/bazel-bin/applications/android/human_pose/rtmcc/aar/rtmcc_pose_aar.aar"

build-android-rtmcc-apk:
	@echo "Building RTMCC Android APK ($(ANDROID_ABI))..."
	@mkdir -p applications/android/human_pose/rtmcc/app/models
	@if [ ! -f models/tflite/pose_detection.tflite ] || [ ! -f models/tflite/efficientnet_rtmcc_pose_f32.tflite ]; then \
		echo "Error: Missing models in models/tflite/ (pose_detection.tflite and efficientnet_rtmcc_pose_f32.tflite)."; \
		exit 1; \
	fi
	cp -f models/tflite/pose_detection.tflite applications/android/human_pose/rtmcc/app/models/
	cp -f models/tflite/efficientnet_rtmcc_pose_f32.tflite applications/android/human_pose/rtmcc/app/models/
	cd mediapipe && $(BAZEL_CMD) build -c opt --strip=always \
		--config=$(ANDROID_CONFIG) \
		//applications/android/human_pose/rtmcc/app:rtmcc_pose_app
	@echo "Android APK built at: mediapipe/bazel-bin/applications/android/human_pose/rtmcc/app/rtmcc_pose_app.apk"

build:
	@echo "Building custom calculators inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //custom/calculators/...

app:
	@echo "Building desktop pose estimation app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/desktop/pose_estimation:pose_estimation_app

app-golfpose-detect:
	@echo "Building desktop GolfPose detection app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/desktop/golfpose_detection:golfpose_detection_app

app-golfpose-bu:
	@echo "Building desktop GolfPose bottom-up (DEKR) pose app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/desktop/golfpose_bu:golfpose_bu_app

CAMERA_ID     ?= 0
SCORE_THR     ?= 0.3
VIDEO         ?= ""
WEB_PORT      ?= 8080
HEATMAP_QUANT ?= fp16

# NOTE: all run targets prefix QT_QPA_PLATFORM=xcb. This machine runs Wayland
# (ubuntu:GNOME), where OpenCV's Qt HighGUI backend silently fails to show the
# imshow window ("QSocketNotifier: Can only be used with threads started with
# QThread"). Forcing the XCB/X11 platform plugin fixes the display.
run-webcam: app
	@echo "Running desktop pose estimation app using webcam $(CAMERA_ID)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
		--calculator_graph_config_file=custom/graphs/human_pose/top_down/pose_estimation.pbtxt \
		--camera_id=$(CAMERA_ID)

run-rtmcc-webcam: app
	@echo "Running top-down SimCC/RTMCC pose estimation app using webcam $(CAMERA_ID)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
		--calculator_graph_config_file=custom/graphs/human_pose/top_down/pose_estimation_rtmcc.pbtxt \
		--camera_id=$(CAMERA_ID)

run-rtmcc-video: app
	@echo "Running top-down SimCC/RTMCC pose estimation app on video $(VIDEO)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
		--calculator_graph_config_file=custom/graphs/human_pose/top_down/pose_estimation_rtmcc.pbtxt \
		--input_video_path=$(VIDEO)

run-heatmap-webcam: app
	@echo "Running 2D Heatmap pose estimation ($(HEATMAP_QUANT)) on webcam $(CAMERA_ID)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
		--calculator_graph_config_file=custom/graphs/human_pose/top_down/pose_estimation_heatmap_$(HEATMAP_QUANT).pbtxt \
		--camera_id=$(CAMERA_ID)

run-heatmap-video: app
	@echo "Running 2D Heatmap pose estimation ($(HEATMAP_QUANT)) on video $(VIDEO)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
		--calculator_graph_config_file=custom/graphs/human_pose/top_down/pose_estimation_heatmap_$(HEATMAP_QUANT).pbtxt \
		--input_video_path=$(VIDEO)

run-golfpose-detect-webcam: app-golfpose-detect
	@echo "Running GolfPose detection app using webcam $(CAMERA_ID) (score threshold $(SCORE_THR))..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/golfpose_detection/golfpose_detection_app \
		--calculator_graph_config_file=custom/graphs/golfpose/golfpose_detection.pbtxt \
		--camera_id=$(CAMERA_ID) \
		--score_threshold=$(SCORE_THR)

run-golfpose-detect-video: app-golfpose-detect
	@echo "Running GolfPose detection app on video $(VIDEO) (score threshold $(SCORE_THR))..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/golfpose_detection/golfpose_detection_app \
		--calculator_graph_config_file=custom/graphs/golfpose/golfpose_detection.pbtxt \
		--input_video_path=$(VIDEO) \
		--score_threshold=$(SCORE_THR)

run-golfpose-bu-webcam: app-golfpose-bu
	@echo "Running GolfPose bottom-up pose app using webcam $(CAMERA_ID)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/golfpose_bu/golfpose_bu_app \
		--calculator_graph_config_file=custom/graphs/golfpose/golf_pose_2d_bu.pbtxt \
		--camera_id=$(CAMERA_ID)

run-golfpose-bu-video: app-golfpose-bu
	@echo "Running GolfPose bottom-up pose app on video $(VIDEO)..."
	cd mediapipe && QT_QPA_PLATFORM=xcb GLOG_logtostderr=1 bazel-bin/applications/desktop/golfpose_bu/golfpose_bu_app \
		--calculator_graph_config_file=custom/graphs/golfpose/golf_pose_2d_bu.pbtxt \
		--input_video_path=$(VIDEO)



# Serve RTMPose human pose browser demo on localhost
run-rtmcc-web:
	@echo "Starting web server at http://localhost:$(WEB_PORT)/applications/web/human_pose/rtmcc/index.html"
	@echo "Open that URL in Chrome or Firefox and allow camera access."
	python3 applications/web/human_pose/rtmcc/server.py $(WEB_PORT)

# Serve RTMCC human pose browser demo on all interfaces (LAN access)
run-rtmcc-web-lan:
	@echo "Starting web server on all interfaces at port $(WEB_PORT)"
	@echo "Access from other devices via your machine's local IP."
	python3 applications/web/human_pose/rtmcc/server.py $(WEB_PORT) 0.0.0.0

# Serve 2D Heatmap human pose browser demo on localhost
run-heatmap-web:
	@echo "Starting web server at http://localhost:$(WEB_PORT)/applications/web/human_pose/heatmap/index.html"
	@echo "Open that URL in Chrome or Firefox and allow camera access."
	python3 applications/web/human_pose/heatmap/server.py $(WEB_PORT)

# Serve 2D Heatmap human pose browser demo on all interfaces (LAN access)
run-heatmap-web-lan:
	@echo "Starting web server on all interfaces at port $(WEB_PORT)"
	@echo "Access from other devices via your machine's local IP."
	python3 applications/web/human_pose/heatmap/server.py $(WEB_PORT) 0.0.0.0

clean:
	cd mediapipe && $(BAZEL_CMD) clean

RELEASE_VERSION ?= v1.1.0

# Package already-compiled Desktop & WASM binaries + models for GitHub Releases
package-release:
	bash scripts/package_release.sh $(RELEASE_VERSION)

#Test Targets
test-model:
	$(CHECK_VENV); \
	echo "Using virtual environment: $$VENV_PATH"; \
	source "$$VENV_PATH/bin/activate" && python3 -m unittest discover -s tests/model -p "test_*.py" -v

test-calculators:
	@echo "Running calculator unit tests inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) test $(BAZEL_FLAGS) //tests/calculators/...

test: test-model test-calculators
