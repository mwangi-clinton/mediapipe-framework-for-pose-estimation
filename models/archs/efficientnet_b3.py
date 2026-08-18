"""
models/archs/efficientnet_b3.py
================================
Architecture specification for the EfficientNet-B3 pose estimation model.

Matching weight file : models/weights/efficientnet_b3.pth
Backbone             : EfficientNet-B3  (feature_dim = 1536)
Keypoints            : 17  (COCO format)
CBAM attention       : disabled
Output heatmap size  : (64, 48)  — matches training configuration

The ``build_model()`` function is the single entry point used by
``scripts/convert_to_tflite.py`` and any other tooling that needs to
reconstruct this model for inference or conversion.
"""

from models.archs.hpe_model import HPEModel

# ──────────────────────────────────────────────────────────────────────────── #
#  Model configuration                                                         #
#  Values inferred from the saved weight file:                                 #
#    channel_reduce.conv.weight shape → (256, 1536, 3, 3) ⇒ feature_dim=1536 #
#    keypoint_head.3.weight shape     → (17, 16, 1, 1)   ⇒ num_keypoints=17  #
#    No 'cbam' keys present           → use_cbam=False                        #
# ──────────────────────────────────────────────────────────────────────────── #
MODEL_CONFIG = {
    "backbone_name"  : "efficientnet",
    "model_arch_type": "b3",
    "model_arch_size": "small",   # unused for EfficientNet, kept for API consistency
    "num_keypoints"  : 17,
    "pretrained"     : False,     # weights are loaded from the .pth file; no ImageNet init
    "out_size"       : (64, 48),
    "use_cbam"       : False,
}


def build_model() -> HPEModel:
    """
    Instantiate an un-loaded HPEModel for EfficientNet-B3.

    Call ``model.load_state_dict(torch.load('models/weights/efficientnet_b3.pth'))``
    to populate the weights after calling this function.

    Returns:
        HPEModel in training mode (call ``.eval()`` before inference/export).
    """
    return HPEModel(**MODEL_CONFIG)
