// DSAIL Pose Estimation — Browser Demo (main.js)
//
// Full browser pipeline — mirrors the native MediaPipe graph exactly:
//
//   custom/graphs/pose_estimation.pbtxt
//   ┌─────────────────────────────────────────────────────────────────────┐
//   │  FlowLimiterCalculator  (rate limiting — handled by rAF here)       │
//   │  FullImageRectCalculator→ center=(W/2,H/2), scale=(W/200,H/200)    │
//   │  UDPPreprocessingCalculator → crop+resize to 192×256, [0,1] float  │
//   │  InferenceCalculator (TFLite) → heatmaps [1,64,48,17] NHWC         │
//   │  KeypointDecodingCalculator (DARK-UDP) → landmarks (x,y,score)     │
//   │  PoseRendererCalculator → skeleton on canvas                        │
//   └─────────────────────────────────────────────────────────────────────┘
//
// The TFLite inference runs inside tfjs-tflite's pre-built WASM module.
// The keypoint decoding runs inside our Emscripten WASM (keypoint_decoder.wasm).

'use strict';

// ── Constants (must match the native pipeline) ───────────────────────────────
const FRAME_W       = 640;
const FRAME_H       = 480;
const MODEL_W       = 192;   // UDPPreprocessingCalculator: target_width_
const MODEL_H       = 256;   // UDPPreprocessingCalculator: target_height_
const HM_W          = 48;    // KeypointDecodingCalculator: kHeatmapW
const HM_H          = 64;    // KeypointDecodingCalculator: kHeatmapH
const NUM_KEYPOINTS = 17;    // COCO-17

// Full-image rect (FullImageRectCalculator equivalent):
//   center = (W/2, H/2)  scale = (W/200, H/200)
const CENTER_X = FRAME_W / 2;
const CENTER_Y = FRAME_H / 2;
const SCALE_X  = FRAME_W / 200;
const SCALE_Y  = FRAME_H / 200;

const VISIBILITY_THRESHOLD = 0.3;

// ── COCO-17 skeleton (PoseRendererCalculator colors + connections) ────────────
const POSE_CONNECTIONS = [
  [0, 1], [0, 2], [1, 3], [2, 4],         // face
  [5, 7], [7, 9], [6, 8], [8, 10],        // arms
  [5, 6], [5, 11], [6, 12], [11, 12],     // torso
  [11, 13], [13, 15], [12, 14], [14, 16], // legs
];
const BONE_COLORS = [
  '#FFAA00','#FFAA00','#FFAA00','#FFAA00', // face
  '#00C8FF','#00C8FF','#FF64C8','#FF64C8', // arms
  '#50DC3C','#50DC3C','#50DC3C','#50DC3C', // torso
  '#FF5050','#FF5050','#A050FF','#A050FF', // legs
];

const KEYPOINT_COLORS = [
  '#FF6B6B', // 0  nose
  '#FF6B6B', // 1  left eye
  '#FF6B6B', // 2  right eye
  '#FF6B6B', // 3  left ear
  '#FF6B6B', // 4  right ear
  '#00C8FF', // 5  left shoulder
  '#FF64C8', // 6  right shoulder
  '#00C8FF', // 7  left elbow
  '#FF64C8', // 8  right elbow
  '#00C8FF', // 9  left wrist
  '#FF64C8', // 10 right wrist
  '#50DC3C', // 11 left hip
  '#50DC3C', // 12 right hip
  '#FF5050', // 13 left knee
  '#A050FF', // 14 right knee
  '#FF5050', // 15 left ankle
  '#A050FF', // 16 right ankle
];

// ── DOM refs ────────────────────────────────────────────────────────────────
const loadingOverlay = document.getElementById('loading-overlay');
const loadingMsg     = document.getElementById('loading-msg');
const statusDot      = document.getElementById('status-dot');
const statusText     = document.getElementById('status-text');
const fpsCounter     = document.getElementById('fps-counter');
const cardInfer      = document.getElementById('card-infer');

function setStatus(msg, state = 'loading') {
  // state: 'loading' | 'ok' | 'error' | 'running'
  statusText.textContent = msg;
  statusDot.className = 'status-dot';
  if (state === 'ok' || state === 'running') statusDot.classList.add(state === 'running' ? 'run' : 'ok');
  if (state === 'error') statusDot.classList.add('err');
  if (loadingMsg) loadingMsg.textContent = msg;
}

function hideLoading() {
  loadingOverlay.classList.add('hidden');
  setTimeout(() => loadingOverlay.remove(), 600);
}

// ── Offscreen canvases ───────────────────────────────────────────────────────
// mirrorCanvas: full-resolution mirrored webcam frame (selfie view)
const mirrorCanvas = new OffscreenCanvas(FRAME_W, FRAME_H);
const mirrorCtx    = mirrorCanvas.getContext('2d');

// modelCanvas: 192×256 model input
const modelCanvas = new OffscreenCanvas(MODEL_W, MODEL_H);
const modelCtx    = modelCanvas.getContext('2d', { willReadFrequently: true });

// Display canvas (shown to user)
const displayCanvas = document.getElementById('output-canvas');
const displayCtx    = displayCanvas.getContext('2d');

// Pre-allocated input float32 buffer (MODEL_H × MODEL_W × 3)
const inputData = new Float32Array(MODEL_W * MODEL_H * 3);

// ── EMA smoothing for keypoints ──────────────────────────────────────────────
// Reduces jitter — same effect as the FlowLimiterCalculator on desktop.
const smoothKps  = new Float32Array(NUM_KEYPOINTS * 3).fill(0);
const ALPHA      = 0.5; // smoothing factor (0=max smooth, 1=no smooth)

function smoothKeypoints(rawKps) {
  for (let i = 0; i < rawKps.length; i++) {
    smoothKps[i] = ALPHA * rawKps[i] + (1 - ALPHA) * smoothKps[i];
  }
  return smoothKps;
}

// ── Skeleton rendering ───────────────────────────────────────────────────────
function drawSkeleton(ctx, kps) {
  // Bones
  ctx.lineWidth = 2.5;
  ctx.lineCap   = 'round';
  for (let c = 0; c < POSE_CONNECTIONS.length; ++c) {
    const [a, b] = POSE_CONNECTIONS[c];
    if (kps[a * 3 + 2] < VISIBILITY_THRESHOLD ||
        kps[b * 3 + 2] < VISIBILITY_THRESHOLD) continue;
    ctx.strokeStyle = BONE_COLORS[c];
    ctx.shadowColor = BONE_COLORS[c];
    ctx.shadowBlur  = 4;
    ctx.beginPath();
    ctx.moveTo(kps[a * 3], kps[a * 3 + 1]);
    ctx.lineTo(kps[b * 3], kps[b * 3 + 1]);
    ctx.stroke();
  }
  ctx.shadowBlur = 0;

  // Keypoint dots
  for (let i = 0; i < NUM_KEYPOINTS; ++i) {
    if (kps[i * 3 + 2] < VISIBILITY_THRESHOLD) continue;
    const x   = kps[i * 3];
    const y   = kps[i * 3 + 1];
    const col = KEYPOINT_COLORS[i];

    // Outer ring (shadow)
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    ctx.fill();

    // Colored dot
    ctx.fillStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur  = 8;
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.shadowBlur = 0;
  }
}

// ── Main ─────────────────────────────────────────────────────────────────────
async function main() {
  // ── Step 1: Load the Emscripten keypoint decoder WASM ───────────────────
  setStatus('Step 1/3 — loading DARK-UDP decoder (WASM)…');
  let decoder, hmPtr, paramsPtr;
  try {
    decoder   = await createKeypointDecoder();
    hmPtr     = decoder._createHeatmapBuffer(1 * HM_H * HM_W * NUM_KEYPOINTS);
    paramsPtr = decoder._createParamsBuffer(4);
    // Write static params: [cx, cy, sx, sy] — full-image rect
    decoder.HEAPF32.set([CENTER_X, CENTER_Y, SCALE_X, SCALE_Y], paramsPtr >> 2);
  } catch (err) {
    setStatus(`WASM load failed: ${err.message}`, 'error');
    throw err;
  }

  // ── Step 2: Load the TFLite model via tfjs-tflite ───────────────────────
  // tfjs-tflite is itself a WASM module compiled by Google. It loads the
  // .tflite file (efficientnet_b0.tflite) from the server and runs inference
  // inside its WASM runtime (with XNNPACK for acceleration).
  setStatus('Step 2/3 — loading TFLite model (WASM inference engine)…');
  let model;
  try {
    // Point to the tfjs-tflite WASM files (served from CDN, must match script version)
    tflite.setWasmPath(
        'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.9/dist/');
    // The model path is relative to the web server root.
    // The server (web/server.py) is configured to serve from the project root,
    // so /models/weights/ maps to <project>/models/weights/.
    model = await tflite.loadTFLiteModel('/models/weights/efficientnet_b0.tflite');
  } catch (err) {
    setStatus(`Model load failed: ${err.message}`, 'error');
    throw err;
  }

  // ── Step 3: Start the webcam ─────────────────────────────────────────────
  setStatus('Step 3/3 — starting webcam…');
  const video = document.getElementById('webcam');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: FRAME_W }, height: { ideal: FRAME_H }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    setStatus(`Camera denied: ${err.message}`, 'error');
    throw err;
  }

  // ── Ready ────────────────────────────────────────────────────────────────
  hideLoading();
  setStatus('Running — WASM pipeline active', 'running');

  let fps        = 0;
  let lastTime   = performance.now();
  let inferMs    = 0;
  let frameCount = 0;

  // ── Per-frame loop ────────────────────────────────────────────────────────
  async function frameLoop() {
    const now = performance.now();
    const dt  = now - lastTime;
    lastTime  = now;

    // Smooth FPS with EMA
    fps = fps * 0.9 + (1000 / dt) * 0.1;
    if (++frameCount % 10 === 0) {
      fpsCounter.textContent = `${fps.toFixed(1)} fps`;
    }

    // ── Preprocess (mirrors UDPPreprocessingCalculator) ───────────────────
    // 1. Mirror horizontally (selfie/webcam convention, like cv::flip)
    mirrorCtx.save();
    mirrorCtx.translate(FRAME_W, 0);
    mirrorCtx.scale(-1, 1);
    mirrorCtx.drawImage(video, 0, 0, FRAME_W, FRAME_H);
    mirrorCtx.restore();

    // 2. Resize to model input (192×256) using bilinear (browser default)
    modelCtx.drawImage(mirrorCanvas, 0, 0, MODEL_W, MODEL_H);
    const rgba = modelCtx.getImageData(0, 0, MODEL_W, MODEL_H).data;

    // 3. Normalize to [0, 1] — uint8 → float32, drop alpha channel
    for (let i = 0, j = 0; i < inputData.length; i += 3, j += 4) {
      inputData[i]     = rgba[j]     / 255;
      inputData[i + 1] = rgba[j + 1] / 255;
      inputData[i + 2] = rgba[j + 2] / 255;
    }

    // ── Inference (tfjs-tflite WASM, mirrors InferenceCalculator) ─────────
    const t0     = performance.now();
    const input  = tf.tensor4d(inputData, [1, MODEL_H, MODEL_W, 3]);
    // model.predict returns heatmaps [1, 64, 48, 17] NHWC — same as TFLite
    const heatmaps = model.predict(input);
    const hmData   = heatmaps.dataSync();   // Float32Array, stays NHWC
    input.dispose();
    heatmaps.dispose();
    const t1 = performance.now();

    // Smooth infer latency
    inferMs = inferMs * 0.8 + (t1 - t0) * 0.2;
    if (frameCount % 10 === 0) {
      cardInfer.innerHTML = `${inferMs.toFixed(0)}<small>ms</small>`;
    }

    // ── Decode keypoints (Emscripten WASM, mirrors KeypointDecodingCalculator)
    // Copy heatmaps into the WASM heap
    decoder.HEAPF32.set(hmData, hmPtr >> 2);
    // decodeKeypoints(N, K, H, W) → pointer to N*K*3 floats (x, y, score)
    const outPtr = decoder._decodeKeypoints(1, NUM_KEYPOINTS, HM_H, HM_W);
    const rawKps = decoder.HEAPF32.subarray(
        outPtr >> 2,
        (outPtr >> 2) + NUM_KEYPOINTS * 3
    );

    // ── Smooth keypoints (reduce jitter) ────────────────────────────────────
    const kps = smoothKeypoints(rawKps);

    // ── Render (mirrors PoseRendererCalculator) ──────────────────────────────
    displayCtx.drawImage(mirrorCanvas, 0, 0);
    drawSkeleton(displayCtx, kps);

    requestAnimationFrame(frameLoop);
  }

  requestAnimationFrame(frameLoop);
}

main().catch((err) => {
  console.error('[DSAIL Pose]', err);
  setStatus(`Fatal error: ${err.message}`, 'error');
});
