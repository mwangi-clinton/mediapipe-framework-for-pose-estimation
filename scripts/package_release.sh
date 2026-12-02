#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-v1.1.0}"
TARGET="${TARGET:-all}" # all | web | desktop
ALLOW_MISSING_MODELS="${ALLOW_MISSING_MODELS:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/release_bundle"
mkdir -p "${OUT_DIR}"

STAGING_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGING_DIR}"' EXIT

POSE_MODEL="${ROOT_DIR}/models/weights/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite"
DETECTOR_MODEL="${ROOT_DIR}/models/tflite/pose_detection.tflite"

MODELS_PRESENT=1
if [[ ! -f "${POSE_MODEL}" || ! -f "${DETECTOR_MODEL}" ]]; then
  if [[ "${ALLOW_MISSING_MODELS}" == "1" ]]; then
    MODELS_PRESENT=0
    echo "Notice: .tflite models not present locally; packaging binaries/SDK without weights."
  else
    echo "Error: Missing required models (${POSE_MODEL} and/or ${DETECTOR_MODEL})." >&2
    exit 1
  fi
fi

create_zip() {
  local src_dir="$1"
  local dest_zip="$2"
  rm -f "${dest_zip}"
  (
    cd "${src_dir}"
    if command -v zip >/dev/null 2>&1; then
      zip -rq "${dest_zip}" .
    else
      python3 -m zipfile -c "${dest_zip}" .
    fi
  )
}

package_web() {
  local wasm_dir="${ROOT_DIR}/applications/web/human_pose/rtmcc/dist"
  local wasm_js="${wasm_dir}/pose_estimation_rtmcc.js"
  local wasm_bin="${wasm_dir}/pose_estimation_rtmcc.wasm"

  # Fall back to bazel-bin outputs when invoked directly after bazel build --config=wasm.
  if [[ ! -f "${wasm_bin}" ]]; then
    local bazel_dist="${ROOT_DIR}/mediapipe/bazel-bin/applications/web/human_pose/rtmcc/dist"
    if [[ -f "${bazel_dist}/pose_estimation_rtmcc.wasm" ]]; then
      mkdir -p "${wasm_dir}/sdk" "${wasm_dir}/models"
      cp -f "${bazel_dist}/pose_estimation_rtmcc.js" "${bazel_dist}/pose_estimation_rtmcc.wasm" "${wasm_dir}/"
      cp -f "${ROOT_DIR}/custom/graphs/human_pose/top_down/pose_estimation_rtmcc_web.pbtxt" \
        "${wasm_dir}/pose_estimation_rtmcc.pbtxt"
      cp -f "${ROOT_DIR}/applications/web/human_pose/rtmcc/worker.js" "${wasm_dir}/"
      cp -f "${ROOT_DIR}/applications/web/human_pose/rtmcc/sdk/pose_estimator_client.js" \
        "${ROOT_DIR}/applications/web/human_pose/rtmcc/sdk/pose_estimator_client.d.ts" \
        "${wasm_dir}/sdk/"
    fi
  fi

  if [[ ! -f "${wasm_bin}" || ! -f "${wasm_js}" ]]; then
    echo "Error: Compiled WASM bundle missing under ${wasm_dir}. Run 'make build-wasm-rtmcc' first." >&2
    exit 1
  fi

  local web_pkg="${STAGING_DIR}/web"
  mkdir -p "${web_pkg}/sdk" "${web_pkg}/models"
  cp -f \
    "${wasm_js}" \
    "${wasm_bin}" \
    "${ROOT_DIR}/custom/graphs/human_pose/top_down/pose_estimation_rtmcc_web.pbtxt" \
    "${ROOT_DIR}/applications/web/human_pose/rtmcc/worker.js" \
    "${web_pkg}/"
  mv -f "${web_pkg}/pose_estimation_rtmcc_web.pbtxt" "${web_pkg}/pose_estimation_rtmcc.pbtxt"
  cp -f \
    "${ROOT_DIR}/applications/web/human_pose/rtmcc/sdk/pose_estimator_client.js" \
    "${ROOT_DIR}/applications/web/human_pose/rtmcc/sdk/pose_estimator_client.d.ts" \
    "${web_pkg}/sdk/"

  if [[ "${MODELS_PRESENT}" == "1" ]]; then
    cp -f "${DETECTOR_MODEL}" "${POSE_MODEL}" "${web_pkg}/models/"
  fi

  cat > "${web_pkg}/README.md" <<'EOF'
# DSAIL Human Pose Estimation — WebAssembly SDK Bundle

Drop this folder into any static host or frontend framework (`public/pose-sdk/`, `static/pose-sdk/`, etc.).
No `COOP`/`COEP` headers are required.

```js
import { PoseEstimatorClient } from './sdk/pose_estimator_client.js';

const client = await PoseEstimatorClient.create({
  baseUrl: '/pose-sdk/',
});
const result = await client.estimateFromSource(videoElement, performance.now(), { mirror: true });
console.log(result.keypoints, result.inferenceMs);
```

If this archive was built without bundled models, place these two files under `models/`:
- `models/pose_detection.tflite`
- `models/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite`
EOF

  local web_archive="${OUT_DIR}/human-pose-web-wasm-${VERSION}.zip"
  create_zip "${web_pkg}" "${web_archive}"
  echo "Created Web WASM release archive: ${web_archive}"
}

find_desktop_binary() {
  local ext=""
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ext=".exe" ;;
  esac

  local candidates=(
    "${ROOT_DIR}/mediapipe/bazel-bin/applications/desktop/pose_estimation/pose_estimation_app${ext}"
  )
  if [[ -L "${ROOT_DIR}/mediapipe/bazel-out" ]]; then
    local bazel_out_dir
    bazel_out_dir="$(readlink -f "${ROOT_DIR}/mediapipe/bazel-out")"
    candidates+=(
      "${bazel_out_dir}/k8-opt/bin/applications/desktop/pose_estimation/pose_estimation_app${ext}"
      "${bazel_out_dir}/x64_windows-opt/bin/applications/desktop/pose_estimation/pose_estimation_app${ext}"
      "${bazel_out_dir}/darwin_arm64-opt/bin/applications/desktop/pose_estimation/pose_estimation_app${ext}"
      "${bazel_out_dir}/darwin_x86_64-opt/bin/applications/desktop/pose_estimation/pose_estimation_app${ext}"
    )
  fi
  for cand in "${candidates[@]}" \
    "/c/b/"*"/execroot/_main/bazel-out/x64_windows-opt/bin/applications/desktop/pose_estimation/pose_estimation_app${ext}"; do
    if [[ -f "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

package_desktop() {
  local desktop_bin
  if ! desktop_bin="$(find_desktop_binary)"; then
    echo "Error: Compiled desktop binary pose_estimation_app not found. Build it first." >&2
    exit 1
  fi

  local uname_s uname_m platform_slug is_windows=0
  uname_s="$(uname -s)"
  uname_m="$(uname -m)"
  case "${uname_s}" in
    Linux)
      if [[ "${uname_m}" == "aarch64" ]]; then
        platform_slug="linux-arm64"
      else
        platform_slug="linux-${uname_m}"
      fi
      ;;
    Darwin)
      platform_slug="macos-${uname_m}"
      ;;
    MINGW*|MSYS*|CYGWIN*)
      platform_slug="windows-x86_64"
      is_windows=1
      ;;
    *)
      platform_slug="${uname_s}-${uname_m}"
      ;;
  esac

  local pkg_name="human-pose-desktop-${platform_slug}-${VERSION}"
  local desktop_root="${STAGING_DIR}/desktop_root"
  local desktop_pkg="${desktop_root}/${pkg_name}"
  rm -rf "${desktop_root}"
  mkdir -p \
    "${desktop_pkg}/run/custom/graphs/human_pose/top_down/subgraph" \
    "${desktop_pkg}/models/weights" \
    "${desktop_pkg}/models/tflite"

  cp -f "${ROOT_DIR}/custom/graphs/human_pose/top_down/pose_estimation_rtmcc.pbtxt" \
    "${desktop_pkg}/run/custom/graphs/human_pose/top_down/"
  cp -f "${ROOT_DIR}/custom/graphs/human_pose/top_down/subgraph/person_detection_cpu.pbtxt" \
    "${desktop_pkg}/run/custom/graphs/human_pose/top_down/subgraph/"

  if [[ "${MODELS_PRESENT}" == "1" ]]; then
    cp -f "${POSE_MODEL}" "${desktop_pkg}/models/weights/"
    cp -f "${DETECTOR_MODEL}" "${desktop_pkg}/models/tflite/"
  fi

  if [[ "${is_windows}" == "1" ]]; then
    cp -f "${desktop_bin}" "${desktop_pkg}/run/pose_estimation_app.exe"
    # Bundle OpenCV runtime DLL next to the executable if built against C:\opencv.
    for dll in "/c/opencv/build/x64/vc15/bin/opencv_world3410.dll" "/c/opencv/build/x64/vc16/bin/"*.dll; do
      if [[ -f "${dll}" ]]; then
        cp -f "${dll}" "${desktop_pkg}/run/"
      fi
    done

    cat > "${desktop_pkg}/run_webcam.bat" <<'EOF'
@echo off
setlocal
pushd "%~dp0run"
pose_estimation_app.exe --calculator_graph_config_file=custom\graphs\human_pose\top_down\pose_estimation_rtmcc.pbtxt %*
popd
EOF
  else
    cp -f "${desktop_bin}" "${desktop_pkg}/run/pose_estimation_app"
    chmod +x "${desktop_pkg}/run/pose_estimation_app"
    if [[ "${uname_s}" == "Darwin" && -d "/usr/local/opt/opencv@3/lib" ]]; then
      mkdir -p "${desktop_pkg}/lib"
      cp -a /usr/local/opt/opencv@3/lib/libopencv_*.dylib "${desktop_pkg}/lib/" 2>/dev/null || true
    fi
    cat > "${desktop_pkg}/run_webcam.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${ROOT_DIR}/lib" ]]; then
  export DYLD_LIBRARY_PATH="${ROOT_DIR}/lib:${DYLD_LIBRARY_PATH:-}"
fi
cd "${ROOT_DIR}/run"
exec ./pose_estimation_app \
  --calculator_graph_config_file=custom/graphs/human_pose/top_down/pose_estimation_rtmcc.pbtxt \
  "$@"
EOF
    chmod +x "${desktop_pkg}/run_webcam.sh"
  fi

  cat > "${desktop_pkg}/README.md" <<'EOF'
# DSAIL Human Pose Estimation — Desktop Release

## Prerequisites
- **Linux**: `libopencv-dev` (or runtime `libopencv-core` / `highgui` / `imgproc` / `videoio` shared libraries)
- **Windows**: `opencv_world3410.dll` is bundled inside `run/`
- **macOS**: OpenCV 4.10.0 `.dylib` libraries are bundled under `lib/` (use `./run_webcam.sh`)

## Models Required
Ensure these files are placed under `models/`:
- `models/weights/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite`
- `models/tflite/pose_detection.tflite`

## Run Webcam Demo
- Linux / macOS: `./run_webcam.sh`
- Windows: `run_webcam.bat`

## Run on a Video File (Headless Benchmark)
- Linux / macOS: `./run_webcam.sh --input_video_path=/path/to/video.mp4 --headless=true`
- Windows: `run_webcam.bat --input_video_path=C:\path\to\video.mp4 --headless=true`

## Thread Auto-Configuration
By default XNNPACK thread count auto-scales to `clamp(hw_threads / 2, 1, 4)`.
Override manually with `--xnnpack_default_num_threads=4`.
EOF

  if [[ "${is_windows}" == "1" ]]; then
    local win_archive="${OUT_DIR}/${pkg_name}.zip"
    create_zip "${desktop_root}" "${win_archive}"
    echo "Created Windows Desktop release archive: ${win_archive}"
  else
    local unix_archive="${OUT_DIR}/${pkg_name}.tar.gz"
    rm -f "${unix_archive}"
    tar -C "${desktop_root}" -czf "${unix_archive}" "${pkg_name}"
    echo "Created Desktop release archive: ${unix_archive}"
  fi
}

case "${TARGET}" in
  all)
    package_web
    package_desktop
    ;;
  web)
    package_web
    ;;
  desktop)
    package_desktop
    ;;
  *)
    echo "Error: Unknown TARGET='${TARGET}' (expected all|web|desktop)" >&2
    exit 1
    ;;
esac
