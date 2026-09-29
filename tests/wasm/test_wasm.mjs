import createWasmModule from '../../tmp_wasm/rtmcc_wasm.js';
import fs from 'fs';

async function testWasm() {
  console.log("Loading WebAssembly module...");
  try {
    const wasmModule = await createWasmModule();
    console.log("WebAssembly module loaded successfully!");

    console.log("Instantiating PoseWasm...");
    const posePipeline = new wasmModule.PoseWasm();
    
    console.log("Reading graph config...");
    const graphConfig = fs.readFileSync('./custom/graphs/human_pose/top_down/pose_estimation_rtmcc_web.pbtxt', 'utf-8');

    console.log("Initializing MediaPipe Graph...");
    // init() reads the graph and starts the graph run
    const initSuccess = posePipeline.init(graphConfig);
    
    if (initSuccess) {
      console.log("✅ SUCCESS! MediaPipe Graph initialized perfectly in WebAssembly!");
    } else {
      console.error("❌ FAILED! MediaPipe Graph failed to initialize. Check graph syntax or missing calculators.");
    }
  } catch (error) {
    console.error("❌ Exception occurred during WASM testing:", error);
  }
}

testWasm();
