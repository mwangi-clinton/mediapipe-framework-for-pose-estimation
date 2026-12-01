# RTMCC Pose Estimation — Android Targets

This directory contains two Bazel Android targets sharing the custom MediaPipe
top-down SimCC/RTMCC pose graph (`custom/graphs/human_pose/top_down/pose_estimation_rtmcc_android_cpu.pbtxt`):

- **`aar/`** (`//applications/android/human_pose/rtmcc/aar:rtmcc_pose_aar.aar`) — Reusable Android Archive (`.aar`) to drop into any Android Studio (Kotlin/Java) app.
- **`app/`** (`//applications/android/human_pose/rtmcc/app:rtmcc_pose_app`) — Standalone CameraX Android APK with live skeleton overlay.

---

## One-Time Android SDK + NDK Setup

Bazel needs both Android SDK (`ANDROID_HOME`) and Android NDK (`ANDROID_NDK_HOME`),
plus `android_sdk_repository` and `android_ndk_repository` configured in `mediapipe/WORKSPACE`.

1. Verify you have an Android NDK installed (e.g. via Android Studio SDK Manager → **NDK (Side by side)**, or MediaPipe's setup script):
   ```bash
   cd mediapipe
   bash ./setup_android_sdk_and_ndk.sh ~/Android/Sdk ~/Android/Sdk/ndk r28b --accept-licenses
   ```
   *(If you already installed the NDK via Android Studio, export `ANDROID_HOME=~/Android/Sdk` and `ANDROID_NDK_HOME=~/Android/Sdk/ndk/<version>`, and ensure `android_sdk_repository`, `android_ndk_repository`, and `bind(name = "android/crosstool", actual = "@androidndk//:toolchain")` are registered in `mediapipe/WORKSPACE`.)*

2. Ensure the TFLite models exist under `models/tflite/`:
   - `models/tflite/pose_detection.tflite`
   - `models/tflite/efficientnet_rtmcc_pose_f32.tflite`

---

## Build Commands

From the repository root:

```bash
# Build reusable AAR (arm64-v8a)
make build-android-rtmcc-aar

# Build standalone APK (arm64-v8a)
make build-android-rtmcc-apk

# Install APK to a connected Android device via ADB
adb install -r mediapipe/bazel-bin/applications/android/human_pose/rtmcc/app/rtmcc_pose_app.apk
```

> **Tip:** For faster mobile inference and smaller APK/AAR size, consider
> quantizing `efficientnet_rtmcc_pose_f32.tflite` (~123 MB) to FP16/INT8 and
> updating `model_path` in `custom/graphs/human_pose/top_down/pose_estimation_rtmcc_android_cpu.pbtxt`.
