// Main UI controller for the RTMCC (SimCC) MediaPipe WASM Pose Estimation Web App.

import { PoseEstimatorClient } from './sdk/pose_estimator_client.js';

const video = document.getElementById('videoElement');
const canvas = document.getElementById('outputCanvas');
const ctx = canvas.getContext('2d');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const statusMessage = document.getElementById('statusMessage');
const statusDot = document.querySelector('.status-dot');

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

const VISIBILITY_THRESHOLD = 0.15;

let stream = null;
let animationId = null;
let client = null;
let latestLandmarks = [];
let smoothedPipeFps = 0;
let smoothedStreamFps = 0;
let lastInferenceMs = 0;
let lastFrameAt = 0;

function setStatus(text, state = '') {
  statusMessage.textContent = text;
  if (loadingText && !loadingOverlay.classList.contains('hidden')) {
    loadingText.textContent = text;
  }
  statusDot.classList.remove('active', 'error');
  if (state) statusDot.classList.add(state);
}

async function initClient() {
  setStatus('Starting RTMCC pose worker...');
  try {
    client = await PoseEstimatorClient.create({
      baseUrl: new URL('./', import.meta.url).href,
      onStatus: (message) => setStatus(message),
      onError: (err) => {
        console.error('[RtmccApp] Worker error:', err);
        setStatus(`Error: ${err.message}`, 'error');
      },
    });
    loadingOverlay.classList.add('hidden');
    setStatus('Ready — click Start Camera', 'active');
    startBtn.disabled = false;
  } catch (err) {
    console.error('[RtmccApp] Initialization error:', err);
    setStatus(`Error: ${err.message || 'Check browser console'}`, 'error');
  }
}

async function startCamera() {
  if (!client) return;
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

    latestLandmarks = [];
    smoothedPipeFps = 0;
    smoothedStreamFps = 0;
    lastInferenceMs = 0;
    lastFrameAt = 0;

    startBtn.disabled = true;
    stopBtn.disabled = false;
    setStatus('Camera active, running RTMCC inference...', 'active');

    renderLoop();
  } catch (err) {
    console.error('[RtmccApp] Camera error:', err);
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
  smoothedPipeFps = 0;
  smoothedStreamFps = 0;
  lastFrameAt = 0;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  startBtn.disabled = !client;
  stopBtn.disabled = true;
  setStatus('Ready', 'active');
}

function renderLoop() {
  if (!stream) return;

  const w = canvas.width;
  const h = canvas.height;
  const now = performance.now();

  if (lastFrameAt > 0 && now > lastFrameAt) {
    const streamFps = 1000 / (now - lastFrameAt);
    smoothedStreamFps = smoothedStreamFps === 0 ? streamFps : smoothedStreamFps * 0.85 + streamFps * 0.15;
  }
  lastFrameAt = now;

  ctx.save();
  ctx.scale(-1, 1);
  ctx.drawImage(video, -w, 0, w, h);
  ctx.restore();

  if (client && !client.isBusy && video.readyState >= 2) {
    client
      .estimateFromSource(video, now, { mirror: true })
      .then((res) => {
        if (!stream || res.skipped) return;
        latestLandmarks = res.landmarks || [];
        lastInferenceMs = res.inferenceMs || 0;
        const instantPipeFps = lastInferenceMs > 0 ? 1000 / lastInferenceMs : 0;
        smoothedPipeFps =
          smoothedPipeFps === 0 ? instantPipeFps : smoothedPipeFps * 0.85 + instantPipeFps * 0.15;
        const kpCount = latestLandmarks.length / 4;
        setStatus(
          `Running — Pipe: ${smoothedPipeFps.toFixed(1)} FPS (${lastInferenceMs.toFixed(0)} ms) | Stream: ${smoothedStreamFps.toFixed(1)} FPS | ${kpCount > 0 ? 'Tracking' : 'Searching...'}`,
          'active',
        );
      })
      .catch((err) => {
        if (!stream) return;
        console.error('[RtmccApp] Inference error:', err);
        setStatus(`Error: ${err.message}`, 'error');
      });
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

startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);
window.addEventListener('beforeunload', () => {
  stopCamera();
  if (client) {
    client.close();
    client = null;
  }
});

initClient();
