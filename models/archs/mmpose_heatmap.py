import sys
import os

# This is the paths that has the configs used to train the model from repo cross architecture knowledge distillation
sys.path.insert(0, os.path.expandvars('$HOME/projects/dsail-projects/cross-architecture-knowledge-distillation'))
import mmpose
from mmpose.apis import init_model

def build_model():
    cfg = os.path.expandvars('$HOME/projects/dsail-projects/cross-architecture-knowledge-distillation/configs/body_2d_keypoint/topdown_heatmap/coco/efficientnet/efficientnet_b5_heatmap_coco_256x192.py')
    
    orig_dir = os.getcwd()
    os.chdir(os.path.expandvars('$HOME/projects/dsail-projects/cross-architecture-knowledge-distillation'))
    model = init_model(cfg, checkpoint=None, device='cpu')
    os.chdir(orig_dir)
    return model
