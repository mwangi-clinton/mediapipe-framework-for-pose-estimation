// Dedicated Web Worker for the RTMCC (SimCC) MediaPipe WASM pose pipeline.

const DEFAULT_POSE_MODEL_PATH = '/models/tflite/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite';
const DEFAULT_DETECTOR_MODEL_PATH = '/models/tflite/pose_detection.tflite';

let wasmModule = null;
let poseEstimator = null;
let stagingPtr = 0;
let stagingSize = 0;

function postStatus(message) {
  self.postMessage({ type: 'status', message });
}

function ensureDir(fs, path) {
  try {
    fs.mkdir(path);
  } catch (err) {
    if (!err || err.errno !== 20) {
      try {
        fs.stat(path);
      } catch {
        throw err;
      }
    }
  }
}

async function fetchRequired(url, label) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${url}): HTTP ${res.status}`);
  }
  return res;
}

async function handleInit(config = {}) {
  try {
    const wasmJsUrl = new URL(
      config.wasmJsUrl || './pose_estimation_rtmcc.js',
      import.meta.url,
    ).href;
    const graphUrl = new URL(
      config.graphUrl || './pose_estimation_rtmcc.pbtxt',
      import.meta.url,
    ).href;
    const poseModelUrl = new URL(
      config.poseModelUrl || './models/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite',
      import.meta.url,
    ).href;
    const detectorModelUrl = new URL(
      config.detectorModelUrl || './models/pose_detection.tflite',
      import.meta.url,
    ).href;

    postStatus('Loading RTMCC WASM runtime...');
    const { default: createPoseEstimator } = await import(/* @vite-ignore */ wasmJsUrl);
    wasmModule = await createPoseEstimator({
      locateFile: (path) => new URL(path, wasmJsUrl).href,
    });

    postStatus('Downloading RTMCC pose graph & TFLite models...');
    const [pbtxt, poseBuf, detBuf] = await Promise.all([
      fetchRequired(graphUrl, 'RTMCC graph config').then((r) => r.text()),
      fetchRequired(poseModelUrl, 'RTMCC pose model').then((r) => r.arrayBuffer()),
      fetchRequired(detectorModelUrl, 'person detector model').then((r) => r.arrayBuffer()),
    ]);

    postStatus('Mounting models in WASM virtual filesystem...');
    ensureDir(wasmModule.FS, '/models');
    ensureDir(wasmModule.FS, '/models/tflite');
    wasmModule.FS.writeFile(DEFAULT_POSE_MODEL_PATH, new Uint8Array(poseBuf));
    wasmModule.FS.writeFile(DEFAULT_DETECTOR_MODEL_PATH, new Uint8Array(detBuf));

    postStatus('Initializing RTMCC MediaPipe graph...');
    poseEstimator = new wasmModule.PoseEstimator();
    const ok = poseEstimator.Init(pbtxt);
    if (!ok) {
      const detail = poseEstimator.GetLastError();
      throw new Error(detail || 'CalculatorGraph initialization failed.');
    }

    self.postMessage({ type: 'ready' });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error('[RtmccPoseWorker] Init error:', err);
    self.postMessage({ type: 'error', message });
  }
}

function handleFrame({ buffer, width, height, timestampMs }) {
  if (!poseEstimator || !wasmModule) return;

  try {
    const rgba = new Uint8Array(buffer);
    const numBytes = rgba.byteLength;

    if (numBytes > stagingSize) {
      if (stagingPtr !== 0) {
        wasmModule._free(stagingPtr);
      }
      stagingPtr = wasmModule._malloc(numBytes);
      stagingSize = numBytes;
    }

    wasmModule.HEAPU8.set(rgba, stagingPtr);

    const t0 = performance.now();
    const ok = poseEstimator.ProcessFrame(stagingPtr, width, height, timestampMs);
    const inferenceMs = performance.now() - t0;

    if (!ok) {
      const detail = poseEstimator.GetLastError();
      self.postMessage({ type: 'error', message: detail || 'ProcessFrame failed' });
      return;
    }

    const landmarks = poseEstimator.GetLandmarks();
    self.postMessage({ type: 'result', landmarks, inferenceMs });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error('[RtmccPoseWorker] ProcessFrame error:', err);
    self.postMessage({ type: 'error', message });
  }
}

function handleClose() {
  if (stagingPtr !== 0 && wasmModule) {
    wasmModule._free(stagingPtr);
    stagingPtr = 0;
    stagingSize = 0;
  }
  if (poseEstimator) {
    poseEstimator.Close();
    poseEstimator.delete();
    poseEstimator = null;
  }
}

self.onmessage = (event) => {
  const { type } = event.data;
  if (type === 'init') {
    handleInit(event.data.config);
  } else if (type === 'frame') {
    handleFrame(event.data);
  } else if (type === 'close') {
    handleClose();
  }
};
