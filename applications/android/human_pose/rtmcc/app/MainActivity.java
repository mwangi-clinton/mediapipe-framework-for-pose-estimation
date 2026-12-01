package com.dsail.mediapipe.rtmccpose;

import android.os.Bundle;
import android.util.Log;
import com.google.mediapipe.formats.proto.LandmarkProto.NormalizedLandmark;
import com.google.mediapipe.formats.proto.LandmarkProto.NormalizedLandmarkList;
import com.google.mediapipe.framework.PacketGetter;
import com.google.protobuf.InvalidProtocolBufferException;

/**
 * Main activity for the real-time RTMCC Top-Down Pose Estimation Android app.
 *
 * Renders the live camera feed with the COCO-17 skeleton overlay produced by
 * PoseRendererCalculator and exposes the 17 normalized pose landmarks on the
 * "pose_landmarks" output stream.
 */
public class MainActivity extends com.google.mediapipe.apps.basic.MainActivity {
  private static final String TAG = "RtmccPoseActivity";
  private static final String OUTPUT_LANDMARKS_STREAM_NAME = "pose_landmarks";

  @Override
  protected void onCreate(Bundle savedInstanceState) {
    super.onCreate(savedInstanceState);

    processor.addPacketCallback(
        OUTPUT_LANDMARKS_STREAM_NAME,
        (packet) -> {
          if (!Log.isLoggable(TAG, Log.VERBOSE)) {
            return;
          }
          try {
            NormalizedLandmarkList poseLandmarks =
                PacketGetter.getProto(packet, NormalizedLandmarkList.class);
            Log.v(
                TAG,
                "[TS:"
                    + packet.getTimestamp()
                    + "] "
                    + formatLandmarksSummary(poseLandmarks));
          } catch (InvalidProtocolBufferException e) {
            Log.e(TAG, "Failed to decode pose_landmarks proto.", e);
          }
        });
  }

  private static String formatLandmarksSummary(NormalizedLandmarkList poseLandmarks) {
    StringBuilder sb = new StringBuilder();
    sb.append("COCO-17 pose landmarks (count=").append(poseLandmarks.getLandmarkCount()).append("):");
    int idx = 0;
    for (NormalizedLandmark lm : poseLandmarks.getLandmarkList()) {
      sb.append("\n  [")
          .append(idx++)
          .append("] (")
          .append(String.format("%.3f", lm.getX()))
          .append(", ")
          .append(String.format("%.3f", lm.getY()))
          .append(") vis=")
          .append(String.format("%.3f", lm.getVisibility()));
    }
    return sb.toString();
  }
}
