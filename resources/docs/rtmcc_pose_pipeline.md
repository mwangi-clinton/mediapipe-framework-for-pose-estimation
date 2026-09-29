# RTMCC Top-Down Pose Estimation Pipeline

This document explains the webcam/video pose pipeline run by:

```bash
make run-rtmcc-webcam CAMERA_ID=0        # webcam
make run-rtmcc-video VIDEO=../demo.mp4   # video file (path relative to mediapipe/)
```

Both targets run `applications/desktop/pose_estimation/demo_run_graph_main.cc`
with the graph `custom/graphs/human_pose/top_down/pose_estimation_rtmcc.pbtxt`.

## Overview

It is a **top-down** pipeline: a person detector finds the person once, a
single-person pose model then tracks them through a region of interest (ROI)
that is re-computed from the previous frame's keypoints. The detector only
re-runs when tracking is lost.

```
webcam/video frame
      │
      ▼
FlowLimiterCalculator            (1 frame in flight, drops instead of queues)
      │
      ▼
tracking ROI from last frame? ──yes──► skip detector, reuse ROI
      │ no
      ▼
PersonDetectionCpu subgraph      (BlazePose detector, SSD anchors, NMS)
      │
      ▼
MMPoseRoiCalculator              (forces tight 3:4 aspect ratio, pads 1.25x)
      │
      ▼
ROI → 192×256 crop → SimCC/RTMCC pose model (TFLite, XNNPack)
      │
      ▼
TensorsToSimCCLandmarksCalculator (argmax + windowed mass decode → 17 COCO keypoints)
      │
      ▼
LandmarkProjectionCalculator     (crop coords → full-image coords)
      │
      ▼
LandmarksHoldCalculator          (hysteresis: holds weak frames before dropping)
      │
      ▼
VisibilitySmoothingCalculator    (low-pass filters visibility scores for smooth fading)
      │
      ▼
LandmarksSmoothingCalculator     (One Euro filter, jitter reduction)
      │
      ├────────────► loopback: landmarks → next frame's MMPoseRoiCalculator
      ▼
PoseRendererCalculator           (draws skeleton with alpha blending) → output_video
```

## Models

| Model | Path | Role | Input | Output |
|---|---|---|---|---|
| BlazePose person detector | `models/tflite/pose_detection.tflite` | Finds the person, returns box + 4 alignment keypoints | 224×224, [-1, 1] | SSD-encoded detections |
| SimCC/RTMCC pose | `models/tflite/efficientnet_rtmcc_pose_f32.tflite` | Predicts 17 COCO keypoints inside the person crop | 192×256, [-2.0, 2.5] | `pred_x` [1,17,384], `pred_y` [1,17,512] |

The pose model uses **SimCC** coordinate classification: instead of heatmaps,
it classifies the x and y coordinate of each keypoint independently into
`size × 2.0` bins (384 horizontal, 512 vertical). 

## The desktop app (`demo_run_graph_main.cc`)

- Opens the webcam via V4L2 (forced, because OpenCV's default backend is
  unreliable on Ubuntu/Wayland), 640×480 @ 30 fps, driver buffer size 1 so the
  overlay is not lagging behind real time.
- Mirrors webcam frames horizontally, converts BGR→RGB, wraps them in
  `mediapipe::ImageFrame` and pushes them into the graph with wall-clock
  timestamps.
- Polls `output_video` and shows it with `cv::imshow`.

## Main graph (`pose_estimation_rtmcc.pbtxt`), node by node

**FlowLimiterCalculator** — admits a new frame only when the previous one has
been rendered (`max_in_flight: 1`). Bounds latency and drops frames instead of
queueing them.

**Tracking loop** (`PreviousLoopbackCalculator` + `PacketPresenceCalculator` +
`GateCalculator`) — caches the ROI computed from last frame's landmarks and
re-emits it. If a previous ROI exists, the gate blocks the frame from the detector.

**PersonDetectionCpu** — runs only on frames where tracking is not alive. Keeps only the best detection using `SplitDetectionVectorCalculator`.

**MMPoseRoiCalculator** (custom) — The core geometric stabilizer. It takes either the raw detection or the previous frame's confident landmarks, finds the tight bounding box, forces a strict 3:4 aspect ratio (to match the 192x256 model input), and pads by 1.25x. This ensures both paths feed the model identical, distortion-free framing.

**ImageToTensorCalculator** — crops `pose_rect` and converts it to a 192×256
float tensor in [-2.0, 2.5]. Uses `keep_aspect_ratio: true` to prevent any coordinate distortion, relying on the `MMPoseRoiCalculator` to provide perfectly sized rects.

**InferenceCalculator** — runs the SimCC/RTMCC model with XNNPack.

**TensorsToSimCCLandmarksCalculator** (custom) — decodes `pred_x`/`pred_y`.
Confidence is calculated as the probability mass in a small window around the argmax (`confidence_window_radius: 5`), yielding highly stable visibility scores in the `0..1` range. The calculator NEVER drops frames, allowing downstream calculators to handle tracking hysteresis.

**LandmarkProjectionCalculator** — maps crop-normalized keypoints back to
full-image normalized coordinates.

**LandmarksHoldCalculator** (custom) — Implements tracking hysteresis. It requires a score of `0.3` to enter tracking, and treats anything below `0.15` as a tracking miss. To prevent violent flickering, it holds the last good landmarks for up to `4` frames during dropouts before finally giving up and triggering the detector.

**VisibilitySmoothingCalculator** — applies a low-pass filter to the visibility scores so the alpha values glide smoothly.

**LandmarksSmoothingCalculator** — MediaPipe's One Euro filter
(`min_cutoff: 0.05`, `beta: 80.0`). Removes high-frequency jitter while staying responsive to fast motion. 

**PoseRendererCalculator** (custom) — draws the COCO-17 skeleton. Instead of binary on/off drawing, it uses OpenCV ROI alpha blending (`cv::addWeighted`) to smoothly fade keypoints and bones in and out of the shadows based on their filtered visibility scores.

## Frame lifecycle summary

- **First frame / tracking lost:** full frame → detector → MMPoseRoiCalculator → pose model.
- **Tracked frames:** previous keypoints → MMPoseRoiCalculator → pose model (detector skipped).
- **Weak pose frame (dropout):** The SimCC decoder emits weak scores. `LandmarksHoldCalculator` holds the previous frame's landmarks. If 4 consecutive frames are weak, tracking is declared lost, and the next frame re-detects.
- **Every frame:** landmarks are One-Euro-smoothed and their visibility is alpha-blended for a perfectly smooth, jitter-free visual experience.

## Related custom files

| File | What it is |
|---|---|
| `pose_estimation_rtmcc.pbtxt` | Main graph |
| `tensors_to_simcc_landmarks_calculator.{cc,h,proto}` | SimCC decode calculator |
| `mmpose_roi_calculator.cc` | Strict 3:4 aspect ratio + padding logic |
| `landmarks_hold_calculator.{cc,h,proto}` | Hysteresis logic (prevents flickering) |
| `pose_renderer_calculator.cc` | Skeleton renderer with ROI alpha fading |
