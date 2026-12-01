// Main UI controller for the 2D Heatmap MediaPipe WASM Pose Estimation Web App.

const video = document.getElementById('videoElement');
const canvas = document.getElementById('outputCanvas');
const ctx = canvas.getContext('2d');
const modelSelect = document.getElementById('modelSelect');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const statusMessage = document.getElementById('statusMessage');
const statusDot = document.querySelector('.status-dot');

const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true });

// COCO-17 skeleton topology with limb colors matching PoseRendererCalculator.
const POSE_CONNECTIONS = [
  { pair: [0, 1], color: '#ffaa00' },
  { pair: [0, 2], color: '#ffaa00' },
  { pair: [1, 3], color: '#ffaa00' },
  { pair: [2, 4], color: '#ffaa00' },
  { pair: [5, 7], color: '#00c8ff' },
  { pair: [7, 9], color: '#00c8ff' },
  { pair: [6, 8], color: '#ff64c8' },
  { pair: [8, 10], color: '#ff64c8' },
  { pair: [5, 6], color: '#50dc3c' },
  { pair: [5, 11], color: '#50dc3c' },
  { pair: [6, 12], color: '#50dc3c' },
  { pair: [11, 12], color: '#50dc3c' },
  { pair: [11, 13], color: '#ff5050' },
  { pair: [13, 15], color: '#ff5050' },
  { pair: [12, 14], color: '#a050ff' },
  { pair: [14, 16], color: '#a050ff' },
];

const VISIBILITY_THRESHOLD = 0.42;

let stream = null;
let animationId = null;
let worker = null;
let workerReady = false;
let workerBusy = false;
let activeModelLabel = '2D Heatmap — FP16';
let latestLandmarks = [];
let smoothedFps = 0;
let lastInferenceMs = 0;

function setStatus(text, state = '') {
  statusMessage.textContent = text;
  if (loadingText && !loadingOverlay.classList.contains('hidden')) {
    loadingText.textContent = text;
  }
  statusDot.classList.remove('active', 'error');
  if (state) statusDot.classList.add(state);
}

function initWorker() {
  const initialModel = modelSelect ? modelSelect.value : 'fp16';
  setStatus('Starting 2D Heatmap pose worker...');
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'status') {
      setStatus(msg.message);
    } else if (msg.type === 'ready') {
      workerReady = true;
      workerBusy = false;
      activeModelLabel = msg.label || activeModelLabel;
      smoothedFps = 0;
      latestLandmarks = [];
      loadingOverlay.classList.add('hidden');
      if (modelSelect) modelSelect.disabled = false;
      startBtn.disabled = Boolean(stream);
      stopBtn.disabled = !stream;
      setStatus(
        stream
          ? `Running [${activeModelLabel}]...`
          : `Ready [${activeModelLabel}] — click Start Camera`,
        'active',
      );
    } else if (msg.type === 'result') {
      workerBusy = false;
      latestLandmarks = msg.landmarks || [];
      lastInferenceMs = msg.inferenceMs || 0;
      const instantFps = lastInferenceMs > 0 ? 1000 / lastInferenceMs : 0;
      smoothedFps = smoothedFps === 0 ? instantFps : smoothedFps * 0.85 + instantFps * 0.15;
      if (stream) {
        const kpCount = latestLandmarks.length / 4;
        setStatus(
          `[${activeModelLabel}] ${smoothedFps.toFixed(1)} FPS (${lastInferenceMs.toFixed(0)} ms) | ${kpCount > 0 ? 'Tracking' : 'Searching...'}`,
          'active',
        );
      }
    } else if (msg.type === 'error') {
      workerBusy = false;
      if (modelSelect) modelSelect.disabled = false;
      console.error('[HeatmapApp] Worker error:', msg.message);
      setStatus(`Error: ${msg.message}`, 'error');
    }
  };

  worker.onerror = (err) => {
    workerBusy = false;
    if (modelSelect) modelSelect.disabled = false;
    console.error('[HeatmapApp] Uncaught worker error:', err);
    setStatus(`Worker error: ${err.message || 'Check browser console'}`, 'error');
  };

  worker.postMessage({ type: 'init', modelId: initialModel });
}

function handleModelChange() {
  if (!worker || !modelSelect) return;
  workerReady = false;
  workerBusy = false;
  latestLandmarks = [];
  smoothedFps = 0;
  modelSelect.disabled = true;
  startBtn.disabled = true;
  loadingOverlay.classList.remove('hidden');
  setStatus('Switching heatmap model...');
  worker.postMessage({ type: 'switchModel', modelId: modelSelect.value });
}

async function startCamera() {
  if (!workerReady) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;
    canvas.width = width;
    canvas.height = height;
    captureCanvas.width = width;
    captureCanvas.height = height;

    latestLandmarks = [];
    smoothedFps = 0;
    workerBusy = false;

    startBtn.disabled = true;
    stopBtn.disabled = false;
    setStatus(`Camera active [${activeModelLabel}], running inference...`, 'active');

    renderLoop();
  } catch (err) {
    console.error('[HeatmapApp] Camera error:', err);
    setStatus(`Camera error: ${err.name} - ${err.message}`, 'error');
  }
}

function stopCamera() {
  if (animationId !== null) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  latestLandmarks = [];
  workerBusy = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  startBtn.disabled = !workerReady;
  stopBtn.disabled = true;
  setStatus(`Ready [${activeModelLabel}]`, 'active');
}

function renderLoop() {
  if (!stream) return;

  const w = canvas.width;
  const h = canvas.height;

  ctx.save();
  ctx.scale(-1, 1);
  ctx.drawImage(video, -w, 0, w, h);
  ctx.restore();

  if (worker && workerReady && !workerBusy && video.readyState >= 2) {
    captureCtx.save();
    captureCtx.scale(-1, 1);
    captureCtx.drawImage(video, -w, 0, w, h);
    captureCtx.restore();

    const imageData = captureCtx.getImageData(0, 0, w, h);
    workerBusy = true;
    worker.postMessage(
      {
        type: 'frame',
        buffer: imageData.data.buffer,
        width: w,
        height: h,
        timestampMs: performance.now(),
      },
      [imageData.data.buffer],
    );
  }

  drawSkeleton(latestLandmarks, w, h);

  animationId = requestAnimationFrame(renderLoop);
}

function drawSkeleton(flatArray, width, height) {
  if (!flatArray || flatArray.length < 4) return;

  const keypoints = [];
  for (let i = 0; i < flatArray.length; i += 4) {
    const nx = flatArray[i];
    const ny = flatArray[i + 1];
    const vis = flatArray[i + 3];
    const inBounds = nx > 0.015 && nx < 0.985 && ny > 0.015 && ny < 0.985;
    keypoints.push({
      x: nx * width,
      y: ny * height,
      z: flatArray[i + 2],
      visibility: vis,
      valid: inBounds && vis >= VISIBILITY_THRESHOLD,
    });
  }

  ctx.lineWidth = 2.5;
  for (const { pair: [startIdx, endIdx], color } of POSE_CONNECTIONS) {
    if (startIdx >= keypoints.length || endIdx >= keypoints.length) continue;
    const p1 = keypoints[startIdx];
    const p2 = keypoints[endIdx];
    if (p1.valid && p2.valid) {
      ctx.strokeStyle = color;
      ctx.globalAlpha = Math.min(1, Math.max(0.45, Math.min(p1.visibility, p2.visibility)));
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }
  }

  for (const kp of keypoints) {
    if (kp.valid) {
      ctx.globalAlpha = Math.min(1, Math.max(0.5, kp.visibility));
      ctx.fillStyle = '#000000';
      ctx.beginPath();
      ctx.arc(kp.x, kp.y, 5, 0, 2 * Math.PI);
      ctx.fill();

      ctx.fillStyle = '#10b981';
      ctx.beginPath();
      ctx.arc(kp.x, kp.y, 3.5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1.0;
}

if (modelSelect) {
  modelSelect.addEventListener('change', handleModelChange);
}
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);
window.addEventListener('beforeunload', () => {
  stopCamera();
  if (worker) {
    worker.postMessage({ type: 'close' });
    worker.terminate();
  }
});

initWorker();
