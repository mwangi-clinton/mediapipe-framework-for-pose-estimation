# Pose Estimation Pipeline

A custom **MediaPipe C++ pipeline** for human pose estimation, developed at [DeKUT-DSAIL](https://github.com/DeKUT-DSAIL). The project uses Google's [MediaPipe framework](https://github.com/google-ai-edge/mediapipe) as an upstream submodule and builds custom calculators, graphs, and models on top of it.

---

## Repository Structure

```
mediapipe-framework-for-pose-estimation/
│
├── mediapipe/                     ← upstream MediaPipe source (git submodule)
│
├── models/                        ← trained / exported pose models (.tflite, .pb, …)
│
├── custom/
│   ├── calculators/
│   │   ├── pose_inference/        ← TFLite / TF inference calculator
│   │   ├── preprocessing/         ← image normalisation / resizing calculator
│   │   └── postprocessing/        ← landmark decoding & rendering calculator
│   └── graphs/
│       └── pose_estimation.pbtxt  ← MediaPipe graph definition
│
├── applications/
│   └── pose_estimation/
│       ├── main.cc                ← C++ runner entry point
│       └── BUILD                  ← Bazel build target
│
├── experiments/                   ← ad-hoc notebooks and experiment scripts
├── tests/                         ← unit and integration tests
├── docs/                          ← design docs, architecture notes
├── scripts/                       ← helper scripts (data prep, evaluation, …)
│
├── BUILD                          ← top-level Bazel BUILD
├── WORKSPACE                      ← Bazel WORKSPACE (references mediapipe submodule)
├── .gitignore
├── README.md
└── LICENSE.txt
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| [Bazel](https://bazel.build/) | ≥ 6.0 |
| GCC / Clang | GCC ≥ 9 or Clang ≥ 11 |
| OpenCV | ≥ 4.x |
| Python (scripts / experiments) | 3.9+ |

---

## Getting Started

### 1. Clone (with submodule)

```bash
git clone --recurse-submodules https://github.com/DeKUT-DSAIL/mediapipe-framework-for-pose-estimation.git
cd mediapipe-framework-for-pose-estimation
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

### 2. Install MediaPipe dependencies

Follow the [MediaPipe installation guide](https://ai.google.dev/edge/mediapipe/framework/getting_started/install) to set up Bazel and system libraries (OpenCV, FFmpeg, etc.).

### 3. Build the pipeline

```bash
bazel build //applications/pose_estimation:pose_estimation_main
```

### 4. Run the pipeline

```bash
bazel-bin/applications/pose_estimation/pose_estimation_main \
    --calculator_graph_config_file=custom/graphs/pose_estimation.pbtxt \
    --input_video_path=<path/to/video.mp4>
```

---

## Custom Calculators

| Calculator | Location | Purpose |
|-----------|----------|---------|
| `PreprocessingCalculator` | `custom/calculators/preprocessing/` | Resize & normalise input frames |
| `PoseInferenceCalculator` | `custom/calculators/pose_inference/` | Run pose model via TFLite |
| `PostprocessingCalculator` | `custom/calculators/postprocessing/` | Decode landmarks & render output |

---

## Models

Place model files (`.tflite`, `.pb`, etc.) under `models/`. Large model files should be managed with [Git LFS](https://git-lfs.github.com/) or [DVC](https://dvc.org/) — they are excluded from standard git tracking via `.gitignore`.

---

## Acknowledgements

- [Google MediaPipe](https://github.com/google-ai-edge/mediapipe) — the underlying graph framework.
- [DeKUT-DSAIL](https://github.com/DeKUT-DSAIL) — Dedan Kimathi University of Technology, Directorate of Scientific Artificial Intelligence Laboratory.
