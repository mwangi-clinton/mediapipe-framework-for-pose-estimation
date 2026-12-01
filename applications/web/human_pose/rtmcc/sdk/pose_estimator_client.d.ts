export declare const COCO_KEYPOINTS: readonly string[];
export declare const COCO_SKELETON_CONNECTIONS: readonly (readonly [number, number])[];

export interface PoseLandmark {
  name: string;
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export interface PoseEstimateResult {
  landmarks: number[];
  keypoints: PoseLandmark[];
  inferenceMs: number;
  skipped: boolean;
}

export interface PoseEstimatorOptions {
  baseUrl?: string;
  workerUrl?: string;
  wasmJsUrl?: string;
  graphUrl?: string;
  poseModelUrl?: string;
  detectorModelUrl?: string;
  skipWhenBusy?: boolean;
  onStatus?: (message: string) => void;
  onError?: (error: Error) => void;
}

export type PoseImageSource =
  | HTMLVideoElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | ImageBitmap
  | ImageData;

export declare class PoseEstimatorClient {
  static create(options?: PoseEstimatorOptions): Promise<PoseEstimatorClient>;
  readonly isBusy: boolean;
  estimate(
    rgbaBufferOrView: ArrayBuffer | ArrayBufferView,
    width: number,
    height: number,
    timestampMs?: number,
  ): Promise<PoseEstimateResult>;
  estimateFromSource(
    source: PoseImageSource,
    timestampMs?: number,
    options?: { mirror?: boolean },
  ): Promise<PoseEstimateResult>;
  close(): void;
}
