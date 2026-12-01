import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

import createPoseEstimator from '../../applications/web/human_pose/rtmcc/pose_estimation_rtmcc.js';

const REPO_ROOT = new URL('../../', import.meta.url);
const GRAPH_PATH = fileURLToPath(
  new URL('custom/graphs/human_pose/top_down/pose_estimation_rtmcc_web.pbtxt', REPO_ROOT),
);
const DETECTOR_MODEL_PATH = fileURLToPath(
  new URL('models/tflite/pose_detection.tflite', REPO_ROOT),
);
const POSE_MODEL_PATH = fileURLToPath(
  new URL('models/weights/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite', REPO_ROOT),
);

function ensureDir(vfs, dirPath) {
  try {
    vfs.mkdir(dirPath);
  } catch (err) {
    if (!err || err.errno !== 20) {
      try {
        vfs.stat(dirPath);
      } catch {
        throw err;
      }
    }
  }
}

async function runTest() {
  console.log('1. Loading WASM module...');
  const wasmModule = await createPoseEstimator({
    locateFile: (file) =>
      fileURLToPath(new URL(`applications/web/human_pose/rtmcc/${file}`, REPO_ROOT)),
  });

  console.log('2. Mounting detector & CAKD pose models in WASM FS...');
  ensureDir(wasmModule.FS, '/models');
  ensureDir(wasmModule.FS, '/models/tflite');
  wasmModule.FS.writeFile(
    '/models/tflite/pose_detection.tflite',
    new Uint8Array(fs.readFileSync(DETECTOR_MODEL_PATH)),
  );
  wasmModule.FS.writeFile(
    '/models/tflite/cakd_nokd_custom_cnn_small_rtmcc_256x192_fp32.tflite',
    new Uint8Array(fs.readFileSync(POSE_MODEL_PATH)),
  );

  console.log('3. Initializing PoseEstimator graph...');
  const graphConfig = fs.readFileSync(GRAPH_PATH, 'utf-8');
  const estimator = new wasmModule.PoseEstimator();
  const initOk = estimator.Init(graphConfig);
  assert.equal(initOk, true, `PoseEstimator.Init failed: ${estimator.GetLastError()}`);

  console.log('4. Running ProcessFrame on synthetic 640x480 RGBA frame...');
  const width = 640;
  const height = 480;
  const numBytes = width * height * 4;
  const ptr = wasmModule._malloc(numBytes);
  assert.notEqual(ptr, 0, 'WASM _malloc failed');

  try {
    const rgba = new Uint8Array(numBytes);
    for (let i = 0; i < numBytes; i += 4) {
      rgba[i] = 128;
      rgba[i + 1] = 128;
      rgba[i + 2] = 128;
      rgba[i + 3] = 255;
    }
    wasmModule.HEAPU8.set(rgba, ptr);

    const frameOk = estimator.ProcessFrame(ptr, width, height, 0);
    assert.equal(frameOk, true, `ProcessFrame failed: ${estimator.GetLastError()}`);

    const landmarks = estimator.GetLandmarks();
    assert.ok(Array.isArray(landmarks), 'GetLandmarks must return an Array');
    console.log(`ProcessFrame succeeded, landmark floats returned: ${landmarks.length}`);
  } finally {
    wasmModule._free(ptr);
    estimator.Close();
    estimator.delete();
  }
}

runTest().catch((err) => {
  console.error('WASM test failed:', err);
  process.exit(1);
});
