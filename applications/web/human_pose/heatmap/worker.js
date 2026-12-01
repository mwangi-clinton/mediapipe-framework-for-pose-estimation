// Dedicated Web Worker for the 2D Heatmap MediaPipe WASM pose pipeline.

import createHeatmapPoseEstimator from './pose_estimation_heatmap.js';

const HEATMAP_MODELS = {
  fp16: {
    label: '2D Heatmap — FP16',
    modelUrl: './models/custom_large_cnn_coordatt_heatmap_fp16.tflite',
  },
  fp32: {
    label: '2D Heatmap — FP32',
    modelUrl: './models/custom_large_cnn_coordatt_heatmap_fp32.tflite',
  },
  int8: {
    label: '2D Heatmap — INT8',
    modelUrl: './models/custom_large_cnn_coordatt_heatmap_int8.tflite',
  },
};

const VFS_MODEL_PATH = '/models/tflite/pose_heatmap_model.tflite';

let wasmModule = null;
let poseEstimator = null;
let detectorMounted = false;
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

function safeUnlink(fs, path) {
  try {
    fs.unlink(path);
  } catch {
    // Ignore if absent
  }
}

async function fetchRequired(url, label) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${url}): HTTP ${res.status}`);
  }
  return res;
}

async function loadModelAndGraph(modelId) {
  const entry = HEATMAP_MODELS[modelId] || HEATMAP_MODELS.fp16;
  const resolvedId = HEATMAP_MODELS[modelId] ? modelId : 'fp16';

  try {
    if (!wasmModule) {
      postStatus('Loading 2D Heatmap WASM runtime...');
      wasmModule = await createHeatmapPoseEstimator({
        locateFile: (path) => new URL(path, import.meta.url).href,
      });
      ensureDir(wasmModule.FS, '/models');
      ensureDir(wasmModule.FS, '/models/tflite');
    }

    if (poseEstimator) {
      poseEstimator.Close();
      poseEstimator.delete();
      poseEstimator = null;
    }
    safeUnlink(wasmModule.FS, VFS_MODEL_PATH);

    postStatus(`Downloading ${entry.label} & graph...`);
    const downloads = [
      fetchRequired('./pose_estimation_heatmap.pbtxt', '2D heatmap graph').then((r) => r.text()),
      fetchRequired(entry.modelUrl, entry.label).then((r) => r.arrayBuffer()),
    ];
    if (!detectorMounted) {
      downloads.push(
        fetchRequired('./models/pose_detection.tflite', 'person detector model').then((r) => r.arrayBuffer()),
      );
    }

    const [pbtxt, poseBuf, detBuf] = await Promise.all(downloads);

    postStatus(`Mounting ${entry.label} (${(poseBuf.byteLength / 1e6).toFixed(1)} MB)...`);
    if (detBuf && !detectorMounted) {
      wasmModule.FS.writeFile('/models/tflite/pose_detection.tflite', new Uint8Array(detBuf));
      detectorMounted = true;
    }
    wasmModule.FS.writeFile(VFS_MODEL_PATH, new Uint8Array(poseBuf));

    postStatus(`Initializing 2D Heatmap MediaPipe graph (${entry.label})...`);
    poseEstimator = new wasmModule.HeatmapPoseEstimator();
    const ok = poseEstimator.Init(pbtxt);
    if (!ok) {
      const detail = poseEstimator.GetLastError();
      throw new Error(detail || 'CalculatorGraph initialization failed.');
    }

    self.postMessage({ type: 'ready', modelId: resolvedId, label: entry.label });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error('[HeatmapPoseWorker] Init error:', err);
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
    console.error('[HeatmapPoseWorker] ProcessFrame error:', err);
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
  if (type === 'init' || type === 'switchModel') {
    loadModelAndGraph(event.data.modelId || 'fp16');
  } else if (type === 'frame') {
    handleFrame(event.data);
  } else if (type === 'close') {
    handleClose();
  }
};
