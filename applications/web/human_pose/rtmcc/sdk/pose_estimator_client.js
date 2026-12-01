/**
 * Framework-agnostic ESM client for DSAIL SimCC/RTMCC MediaPipe WASM Pose Estimation.
 * Works in React, Next.js, Vue, Vite, or plain HTML without COOP/COEP headers.
 */

export const COCO_KEYPOINTS = [
  'nose',
  'left_eye',
  'right_eye',
  'left_ear',
  'right_ear',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
  'left_hip',
  'right_hip',
  'left_knee',
  'right_knee',
  'left_ankle',
  'right_ankle',
];

export const COCO_SKELETON_CONNECTIONS = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 6], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

const DEFAULT_POSE_MODEL_FILE = 'cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite';
const DEFAULT_DETECTOR_MODEL_FILE = 'pose_detection.tflite';

function resolveBaseUrl(baseUrl) {
  if (baseUrl) {
    return baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  }
  return new URL('../', import.meta.url).href;
}

function toKeypoints(flatLandmarks) {
  const keypoints = [];
  for (let i = 0, k = 0; i + 3 < flatLandmarks.length; i += 4, k += 1) {
    keypoints.push({
      name: COCO_KEYPOINTS[k] || `kp_${k}`,
      x: flatLandmarks[i],
      y: flatLandmarks[i + 1],
      z: flatLandmarks[i + 2],
      visibility: flatLandmarks[i + 3],
    });
  }
  return keypoints;
}

export class PoseEstimatorClient {
  constructor(worker, options) {
    this._worker = worker;
    this._skipWhenBusy = options.skipWhenBusy;
    this._busy = false;
    this._closed = false;
    this._pendingResolve = null;
    this._pendingReject = null;
    this._lastResult = {
      landmarks: [],
      keypoints: [],
      inferenceMs: 0,
      skipped: false,
    };
    this._captureCanvas = null;
    this._captureCtx = null;

    this._worker.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === 'status') {
        if (options.onStatus) options.onStatus(msg.message);
      } else if (msg.type === 'result') {
        this._busy = false;
        const landmarks = msg.landmarks || [];
        const result = {
          landmarks,
          keypoints: toKeypoints(landmarks),
          inferenceMs: msg.inferenceMs || 0,
          skipped: false,
        };
        this._lastResult = result;
        if (this._pendingResolve) {
          const resolve = this._pendingResolve;
          this._pendingResolve = null;
          this._pendingReject = null;
          resolve(result);
        }
      } else if (msg.type === 'error') {
        this._busy = false;
        const err = new Error(msg.message || 'Pose worker error');
        if (this._pendingReject) {
          const reject = this._pendingReject;
          this._pendingResolve = null;
          this._pendingReject = null;
          reject(err);
        } else if (options.onError) {
          options.onError(err);
        }
      }
    };

    this._worker.onerror = (err) => {
      this._busy = false;
      const error = err instanceof Error ? err : new Error(err?.message || 'Worker error');
      if (this._pendingReject) {
        const reject = this._pendingReject;
        this._pendingResolve = null;
        this._pendingReject = null;
        reject(error);
      } else if (options.onError) {
        options.onError(error);
      }
    };
  }

  /**
   * Creates and initializes a PoseEstimatorClient backed by a Web Worker.
   */
  static async create(userOptions = {}) {
    const base = resolveBaseUrl(userOptions.baseUrl);
    const config = {
      wasmJsUrl: userOptions.wasmJsUrl || new URL('pose_estimation_rtmcc.js', base).href,
      graphUrl: userOptions.graphUrl || new URL('pose_estimation_rtmcc.pbtxt', base).href,
      poseModelUrl: userOptions.poseModelUrl || new URL(`models/${DEFAULT_POSE_MODEL_FILE}`, base).href,
      detectorModelUrl:
        userOptions.detectorModelUrl || new URL(`models/${DEFAULT_DETECTOR_MODEL_FILE}`, base).href,
    };
    const workerUrl = userOptions.workerUrl || new URL('worker.js', base).href;
    const worker = new Worker(workerUrl, { type: 'module' });

    await new Promise((resolve, reject) => {
      const onMessage = (event) => {
        const msg = event.data;
        if (msg.type === 'status') {
          if (userOptions.onStatus) userOptions.onStatus(msg.message);
        } else if (msg.type === 'ready') {
          cleanup();
          resolve();
        } else if (msg.type === 'error') {
          cleanup();
          reject(new Error(msg.message || 'Failed to initialize PoseEstimator WASM worker'));
        }
      };
      const onError = (err) => {
        cleanup();
        reject(new Error(err?.message || 'PoseEstimator worker failed to load'));
      };
      const cleanup = () => {
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
      };
      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);
      worker.postMessage({ type: 'init', config });
    });

    return new PoseEstimatorClient(worker, {
      skipWhenBusy: userOptions.skipWhenBusy !== false,
      onStatus: userOptions.onStatus,
      onError: userOptions.onError,
    });
  }

  get isBusy() {
    return this._busy;
  }

  /**
   * Runs pose estimation on an RGBA pixel buffer (ArrayBuffer or TypedArray).
   */
  estimate(rgbaBufferOrView, width, height, timestampMs = performance.now()) {
    if (this._closed) {
      return Promise.reject(new Error('PoseEstimatorClient has been closed.'));
    }
    if (this._busy) {
      if (this._skipWhenBusy) {
        return Promise.resolve({ ...this._lastResult, skipped: true });
      }
      return Promise.reject(new Error('PoseEstimatorClient is busy processing the previous frame.'));
    }

    let buffer;
    if (rgbaBufferOrView instanceof ArrayBuffer) {
      buffer = rgbaBufferOrView;
    } else if (ArrayBuffer.isView(rgbaBufferOrView)) {
      if (
        rgbaBufferOrView.byteOffset === 0 &&
        rgbaBufferOrView.byteLength === rgbaBufferOrView.buffer.byteLength
      ) {
        buffer = rgbaBufferOrView.buffer;
      } else {
        buffer = rgbaBufferOrView.buffer.slice(
          rgbaBufferOrView.byteOffset,
          rgbaBufferOrView.byteOffset + rgbaBufferOrView.byteLength,
        );
      }
    } else {
      return Promise.reject(new TypeError('Expected ArrayBuffer or TypedArray of RGBA bytes.'));
    }

    this._busy = true;
    return new Promise((resolve, reject) => {
      this._pendingResolve = resolve;
      this._pendingReject = reject;
      this._worker.postMessage(
        { type: 'frame', buffer, width, height, timestampMs },
        [buffer],
      );
    });
  }

  /**
   * Convenience helper for HTMLVideoElement, HTMLCanvasElement, OffscreenCanvas,
   * ImageBitmap, or ImageData.
   */
  estimateFromSource(source, timestampMs = performance.now(), { mirror = false } = {}) {
    if (this._closed) {
      return Promise.reject(new Error('PoseEstimatorClient has been closed.'));
    }
    if (this._busy && this._skipWhenBusy) {
      return Promise.resolve({ ...this._lastResult, skipped: true });
    }
    if (source instanceof ImageData) {
      return this.estimate(source.data, source.width, source.height, timestampMs);
    }

    const width = source.videoWidth || source.width;
    const height = source.videoHeight || source.height;
    if (!width || !height) {
      return Promise.resolve({ ...this._lastResult, skipped: true });
    }

    if (!this._captureCanvas) {
      this._captureCanvas =
        typeof OffscreenCanvas !== 'undefined'
          ? new OffscreenCanvas(width, height)
          : document.createElement('canvas');
      this._captureCtx = this._captureCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (this._captureCanvas.width !== width || this._captureCanvas.height !== height) {
      this._captureCanvas.width = width;
      this._captureCanvas.height = height;
    }

    const ctx = this._captureCtx;
    if (mirror) {
      ctx.save();
      ctx.scale(-1, 1);
      ctx.drawImage(source, -width, 0, width, height);
      ctx.restore();
    } else {
      ctx.drawImage(source, 0, 0, width, height);
    }
    const imageData = ctx.getImageData(0, 0, width, height);
    return this.estimate(imageData.data, width, height, timestampMs);
  }

  close() {
    if (this._closed) return;
    this._closed = true;
    this._busy = false;
    if (this._pendingReject) {
      this._pendingReject(new Error('PoseEstimatorClient closed.'));
      this._pendingResolve = null;
      this._pendingReject = null;
    }
    this._worker.postMessage({ type: 'close' });
    this._worker.terminate();
  }
}
