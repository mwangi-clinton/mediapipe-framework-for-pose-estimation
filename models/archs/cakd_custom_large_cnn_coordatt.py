import os
import sys

# Builds the CustomLargeCNN + CoordAttention + HeatmapHead architecture from the
# cross-architecture-knowledge-distillation repository.
CAKD_ROOT = os.path.expandvars(
    "$HOME/projects/dsail-projects/cross-architecture-knowledge-distillation"
)
DEFAULT_CONFIG = os.path.join(
    CAKD_ROOT,
    "configs/body_2d_keypoint/topdown_heatmap/coco/custom_cnn/"
    "custom_large_cnn_coordatt_heatmap_coco_256x192.py",
)


def build_model(config_path: str = DEFAULT_CONFIG):
    if CAKD_ROOT not in sys.path:
        sys.path.insert(0, CAKD_ROOT)

    import mmpose  # noqa: F401
    from mmpose.apis import init_model

    orig_dir = os.getcwd()
    try:
        os.chdir(CAKD_ROOT)
        model = init_model(config_path, checkpoint=None, device="cpu")
    finally:
        os.chdir(orig_dir)
    return model
