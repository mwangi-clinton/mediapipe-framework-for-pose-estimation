#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/rect.pb.h"
#include <vector>
#include <memory>

namespace dsail {

class FullImageRectCalculator : public mediapipe::CalculatorBase {
 public:
  static absl::Status GetContract(mediapipe::CalculatorContract* cc) {
    cc->Inputs().Tag("IMAGE").Set<mediapipe::ImageFrame>();
    cc->Outputs().Tag("NORM_RECTS").Set<std::vector<mediapipe::NormalizedRect>>();
    return absl::OkStatus();
  }

  absl::Status Open(mediapipe::CalculatorContext* cc) override {
    return absl::OkStatus();
  }

  absl::Status Process(mediapipe::CalculatorContext* cc) override {
    if (cc->Inputs().Tag("IMAGE").IsEmpty()) {
      return absl::OkStatus();
    }
    
    auto rects = std::make_unique<std::vector<mediapipe::NormalizedRect>>();
    mediapipe::NormalizedRect rect;
    rect.set_x_center(0.5f);
    rect.set_y_center(0.5f);
    rect.set_width(1.0f);
    rect.set_height(1.0f);
    rect.set_rotation(0.0f);
    rects->push_back(rect);
    
    cc->Outputs().Tag("NORM_RECTS").Add(rects.release(), cc->InputTimestamp());
    return absl::OkStatus();
  }
};

REGISTER_CALCULATOR(FullImageRectCalculator);

}  // namespace dsail
