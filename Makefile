# Desktop (native, Bazel):
#   make run-webcam       build + run the native C++ pipeline with webcam
#
# Browser (WebAssembly):
#   make build-wasm       (re)compile applications/web/wasm/keypoint_decoder.cpp → .wasm
#   make run-web          serve the browser demo at http://localhost:8080
#   make run-web-lan      serve on all interfaces (LAN access, port 8080)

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

.PHONY: build test app run-webcam clean

build:
	@echo "Building custom calculators inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //custom/calculators/...

test:
	@echo "Running tests inside MediaPipe submodule using Bazel $(BAZEL_VERSION)..."
	cd mediapipe && $(BAZEL_CMD) test $(BAZEL_FLAGS) //custom/tests/...

app:
	@echo "Building desktop pose estimation app..."
	cd mediapipe && $(BAZEL_CMD) build $(BAZEL_FLAGS) //applications/desktop/pose_estimation:pose_estimation_app

CAMERA_ID ?= 0

run-webcam: app
	@echo "Running desktop pose estimation app using webcam $(CAMERA_ID)..."
	cd mediapipe && GLOG_logtostderr=1 bazel-bin/applications/desktop/pose_estimation/pose_estimation_app \
	--calculator_graph_config_file=custom/graphs/pose_estimation.pbtxt \
	--camera_id=$(CAMERA_ID)

clean:
	cd mediapipe && $(BAZEL_CMD) clean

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
