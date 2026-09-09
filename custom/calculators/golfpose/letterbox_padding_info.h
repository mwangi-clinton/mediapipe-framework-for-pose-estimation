#ifndef CUSTOM_CALCULATORS_GOLFPOSE_LETTERBOX_PADDING_INFO_H_
#define CUSTOM_CALCULATORS_GOLFPOSE_LETTERBOX_PADDING_INFO_H_

namespace dsail {

struct LetterboxPaddingInfo {
  int orig_width = 0;
  int orig_height = 0;
  int target_width = 640;
  int target_height = 640;
  float scale = 1.0f;
  float pad_x = 0.0f;
  float pad_y = 0.0f;
};

}  // namespace dsail

#endif  // CUSTOM_CALCULATORS_GOLFPOSE_LETTERBOX_PADDING_INFO_H_
