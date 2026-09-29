#include <emscripten/bind.h>
#include <emscripten/emscripten.h>
#include "mediapipe/framework/calculator_graph.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/landmark.pb.h"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/port/status.h"

using namespace emscripten;

class PoseWasm {
public:
  PoseWasm() {}

  bool init(const std::string& graph_text) {
    mediapipe::CalculatorGraphConfig config =
        mediapipe::ParseTextProtoOrDie<mediapipe::CalculatorGraphConfig>(graph_text);

    auto status = graph_.Initialize(config);
    if (!status.ok()) {
      printf("Graph initialization failed: %s\n", status.ToString().c_str());
      return false;
    }

    auto poller_status = graph_.AddOutputStreamPoller("pose_landmarks");
    if (!poller_status.ok()) {
      printf("Poller initialization failed: %s\n", poller_status.status().ToString().c_str());
      return false;
    }
    poller_ = std::make_unique<mediapipe::OutputStreamPoller>(std::move(poller_status.value()));

    status = graph_.StartRun({});
    if (!status.ok()) {
      printf("Graph start failed: %s\n", status.ToString().c_str());
      return false;
    }
    
    // Pre-allocate 17 landmarks * 4 (x, y, z, visibility)
    landmarks_data_.resize(17 * 4, 0.0f);
    return true;
  }

  bool processFrame(intptr_t rgba_ptr, int width, int height, double timestamp_us) {
    // Create an SRGBA ImageFrame (JS canvas gives us RGBA)
    auto image_frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGBA, width, height, mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    
    // Copy the pixel data since the graph might buffer the frame (FlowLimiter)
    std::memcpy(image_frame->MutablePixelData(), reinterpret_cast<const void*>(rgba_ptr), width * height * 4);

    auto timestamp = mediapipe::Timestamp(static_cast<int64_t>(timestamp_us));
    auto status = graph_.AddPacketToInputStream(
        "input_video", mediapipe::Adopt(image_frame.release()).At(timestamp));
    
    if (!status.ok()) return false;

    // Poll the output stream
    mediapipe::Packet packet;
    if (poller_->Next(&packet)) {
      if (!packet.IsEmpty()) {
        const auto& landmarks = packet.Get<mediapipe::NormalizedLandmarkList>();
        for (int i = 0; i < landmarks.landmark_size() && i < 17; ++i) {
          const auto& lm = landmarks.landmark(i);
          landmarks_data_[i * 4 + 0] = lm.x();
          landmarks_data_[i * 4 + 1] = lm.y();
          landmarks_data_[i * 4 + 2] = lm.z();
          landmarks_data_[i * 4 + 3] = lm.visibility();
        }
        return true;
      }
    }
    return false;
  }

  val getLandmarks() {
    return val(typed_memory_view(landmarks_data_.size(), landmarks_data_.data()));
  }

private:
  mediapipe::CalculatorGraph graph_;
  std::unique_ptr<mediapipe::OutputStreamPoller> poller_;
  std::vector<float> landmarks_data_;
};

EMSCRIPTEN_BINDINGS(pose_wasm_module) {
  class_<PoseWasm>("PoseWasm")
      .constructor<>()
      .function("init", &PoseWasm::init)
      .function("processFrame", &PoseWasm::processFrame)
      .function("getLandmarks", &PoseWasm::getLandmarks);
}
