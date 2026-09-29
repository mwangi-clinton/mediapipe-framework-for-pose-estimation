'use strict';

const FRAME_W       = 640;
const FRAME_H       = 480;
const MODEL_W       = 192;   
const MODEL_H       = 256;   
const HM_W          = 48;    
const HM_H          = 64;    
const NUM_KEYPOINTS = 17;   

const CENTER_X = FRAME_W / 2;
const CENTER_Y = FRAME_H / 2;
const SCALE_X  = FRAME_W / 200;
const SCALE_Y  = FRAME_H / 200;

const VISIBILITY_THRESHOLD = 0.3;

const POSE_CONNECTIONS = [
  [0, 1], [0, 2], [1, 3], [2, 4],         
  [5, 7], [7, 9], [6, 8], [8, 10],        
  [5, 6], [5, 11], [6, 12], [11, 12],     
  [11, 13], [13, 15], [12, 14], [14, 16], 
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

const mirrorCanvas = new OffscreenCanvas(FRAME_W, FRAME_H);
const mirrorCtx    = mirrorCanvas.getContext('2d');

const modelCanvas = new OffscreenCanvas(MODEL_W, MODEL_H);
const modelCtx    = modelCanvas.getContext('2d', { willReadFrequently: true });

// Display canvas (shown to user)
const displayCanvas = document.getElementById('output-canvas');
const displayCtx    = displayCanvas.getContext('2d');

// Pre-allocated input float32 buffer (MODEL_H × MODEL_W × 3)
const inputData = new Float32Array(MODEL_W * MODEL_H * 3);

// EMA smoothing for keypoints
const smoothKps  = new Float32Array(NUM_KEYPOINTS * 3).fill(0);
const ALPHA      = 0.5; // smoothing factor (0=max smooth, 1=no smooth)

function smoothKeypoints(rawKps) {
  for (let i = 0; i < rawKps.length; i++) {
    smoothKps[i] = ALPHA * rawKps[i] + (1 - ALPHA) * smoothKps[i];
  }
  return smoothKps;
}

// Skeleton rendering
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

  for (let i = 0; i < NUM_KEYPOINTS; ++i) {
    if (kps[i * 3 + 2] < VISIBILITY_THRESHOLD) continue;
    const x   = kps[i * 3];
    const y   = kps[i * 3 + 1];
    const col = KEYPOINT_COLORS[i];

    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    ctx.fill();

    ctx.fillStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur  = 8;
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.shadowBlur = 0;
  }
}

async function main() {
  // ── Step 1: Load the TFLite model via tfjs-tflite ───────────────────────
  // tfjs-tflite is itself a WASM module compiled by Google. It loads the
  // .tflite file from the server and runs inference inside its WASM runtime.
  // tfjs-tflite is itself a WASM module compiled by Google. It loads the
  // .tflite file (efficientnet_b0.tflite) from the server and runs inference
  // inside its WASM runtime (with XNNPACK for acceleration).
  setStatus('Step 1/2 — loading TFLite model (WASM inference engine)…');
  let model;
  try {
    // Point to the tfjs-tflite WASM files (served from CDN, must match script version)
    tflite.setWasmPath(
        'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.9/dist/');
    // Fetch manually to verify the download size
    setStatus('Step 1/2 — downloading model (118 MB)…');
    const response = await fetch('/models/tflite/efficientnet_rtmcc_fp16.tflite');
    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
    const buffer = await response.arrayBuffer();
    console.log(`Downloaded model, size: ${buffer.byteLength} bytes`);
    
    setStatus('Step 1/2 — initializing TFLite WASM engine…');
    model = await tflite.loadTFLiteModel(buffer);
  } catch (err) {
    setStatus(`Model load failed: ${err.message}`, 'error');
    throw err;
  }

  // ── Step 3: Start the webcam ─────────────────────────────────────────────
  setStatus('Step 2/2 — starting webcam…');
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

  hideLoading();
  setStatus('Running — SimCC pipeline active', 'running');

  let fps        = 0;
  let lastTime   = performance.now();
  let inferMs    = 0;
  let frameCount = 0;
  let prevKps    = null;

  async function frameLoop() {
    const now = performance.now();
    const dt  = now - lastTime;
    lastTime  = now;
    fps = fps * 0.9 + (1000 / dt) * 0.1;
    if (++frameCount % 10 === 0) {
      fpsCounter.textContent = `${fps.toFixed(1)} fps`;
    }

    // Preprocess
    // 1. Mirror horizontally (selfie/webcam convention)
    mirrorCtx.save();
    mirrorCtx.translate(FRAME_W, 0);
    mirrorCtx.scale(-1, 1);
    mirrorCtx.drawImage(video, 0, 0, FRAME_W, FRAME_H);
    mirrorCtx.restore();

    // 2. Resize to model input (192×256) using bilinear (browser default)
    // The webcam is 640x480 (4:3). The model expects 192x256 (3:4).
    // To prevent severe distortion (which breaks the model), we take a 3:4 center crop.
    // A 3:4 crop of a 480 height image is 360 width.
    const cropW = FRAME_H * (MODEL_W / MODEL_H); // 480 * (192/256) = 360
    const cropX = (FRAME_W - cropW) / 2;         // (640 - 360) / 2 = 140
    
    modelCtx.drawImage(mirrorCanvas, cropX, 0, cropW, FRAME_H, 0, 0, MODEL_W, MODEL_H);
    const rgba = modelCtx.getImageData(0, 0, MODEL_W, MODEL_H).data;

    // 3. Normalize to [-2.0, 2.5] for RTMPose
    for (let i = 0, j = 0; i < inputData.length; i += 3, j += 4) {
      inputData[i]     = (rgba[j]     / 255) * 4.5 - 2.0;
      inputData[i + 1] = (rgba[j + 1] / 255) * 4.5 - 2.0;
      inputData[i + 2] = (rgba[j + 2] / 255) * 4.5 - 2.0;
    }

    // Inference
    const t0     = performance.now();
    const input  = tf.tensor4d(inputData, [1, MODEL_H, MODEL_W, 3]);
    const outTensors = model.predict(input);
    // RTMPose returns two tensors: pred_x and pred_y
    let tensors = [];
    if (outTensors instanceof tf.Tensor) {
      tensors = [outTensors];
    } else if (Array.isArray(outTensors)) {
      tensors = outTensors;
    } else {
      tensors = Object.values(outTensors);
    }

    if (tensors.length < 2) {
      throw new Error(`Expected 2 output tensors from SimCC, got ${tensors.length}`);
    }

    const tData1 = tensors[0].dataSync();
    const tData2 = tensors[1].dataSync();
    
    // Determine which is pred_x (size 17*384) and which is pred_y (size 17*512)
    let pred_x, pred_y;
    if (tData1.length === 17 * 384) {
      pred_x = tData1; pred_y = tData2;
    } else {
      pred_x = tData2; pred_y = tData1;
    }
    
    input.dispose();
    tensors.forEach(t => t.dispose());
    const t1 = performance.now();

    // Smooth infer latency
    inferMs = inferMs * 0.8 + (t1 - t0) * 0.2;
    if (frameCount % 10 === 0) {
      cardInfer.innerHTML = `${inferMs.toFixed(0)}<small>ms</small>`;
    }

    // Decode SimCC keypoints natively in JS
    const rawKps = new Float32Array(NUM_KEYPOINTS * 3);
    const SPLIT_RATIO = 2.0;
    const W_BINS = 384;
    const H_BINS = 512;
    const RADIUS = 5;

    for (let k = 0; k < NUM_KEYPOINTS; k++) {
      const k_w = k * W_BINS;
      const k_h = k * H_BINS;

      let maxXV = -10000, maxXI = 0;
      for (let i = 0; i < W_BINS; i++) {
        const v = pred_x[k_w + i];
        if (v > maxXV) { maxXV = v; maxXI = i; }
      }
      let maxYV = -10000, maxYI = 0;
      for (let i = 0; i < H_BINS; i++) {
        const v = pred_y[k_h + i];
        if (v > maxYV) { maxYV = v; maxYI = i; }
      }

      let massX = 0, sumX = 0, comX = 0;
      for(let i = 0; i < W_BINS; i++) {
        const e = Math.exp(pred_x[k_w + i] - maxXV); // Shift for numerical stability
        sumX += e;
        if (Math.abs(i - maxXI) <= RADIUS) {
            massX += e;
            comX += i * e;
        }
      }
      let massY = 0, sumY = 0, comY = 0;
      for(let i = 0; i < H_BINS; i++) {
        const e = Math.exp(pred_y[k_h + i] - maxYV);
        sumY += e;
        if (Math.abs(i - maxYI) <= RADIUS) {
            massY += e;
            comY += i * e;
        }
      }

      const conf = Math.min(massX / sumX, massY / sumY);
      
      // Use Center of Mass for smooth sub-pixel precision instead of pure ArgMax!
      const finalX = massX > 0 ? (comX / massX) : maxXI;
      const finalY = massY > 0 ? (comY / massY) : maxYI;
      
      // Reverse the center crop math to map keypoints back to the original 640x480 canvas
      rawKps[k * 3]     = ((finalX / SPLIT_RATIO) / MODEL_W) * cropW + cropX;
      rawKps[k * 3 + 1] = ((finalY / SPLIT_RATIO) / MODEL_H) * FRAME_H;
      rawKps[k * 3 + 2] = conf;
    }

    // Smooth keypoints 
    const kps = smoothKeypoints(rawKps);

    // Teleportation Check (Anti-Frankenstein Glitch)
    let isGlitched = false;
    if (prevKps) {
      // Use the nose (index 0) to check distance, format is [x, y, score]
      if (kps[2] > VISIBILITY_THRESHOLD && prevKps[2] > VISIBILITY_THRESHOLD) {
        const dx = kps[0] - prevKps[0];
        const dy = kps[1] - prevKps[1];
        const dist = Math.sqrt(dx * dx + dy * dy);
        // If the nose moves more than 150 pixels in a single frame (~33ms), it's a glitch
        if (dist > 150) {
          isGlitched = true;
        }
      }
    }

    if (isGlitched) {
      // Reset smoothing so it doesn't lock onto the background person
      smoothKps.fill(0);
      prevKps = null;
    } else {
      if (!prevKps) prevKps = new Float32Array(NUM_KEYPOINTS * 3);
      prevKps.set(kps);
    }

    // Render
    displayCtx.drawImage(mirrorCanvas, 0, 0);
    if (!isGlitched) {
      drawSkeleton(displayCtx, kps);
    }

    requestAnimationFrame(frameLoop);
  }

  requestAnimationFrame(frameLoop);
}

main().catch((err) => {
  console.error('[DSAIL Pose]', err);
  setStatus(`Fatal error: ${err.message}`, 'error');
});
