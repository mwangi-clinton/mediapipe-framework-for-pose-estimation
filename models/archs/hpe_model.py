"""
models/archs/hpe_model.py
=========================
Human Pose Estimation (HPE) Model definition.

Supports multiple CNN backbones:
  - ResNet50
  - MobileNetV4  (small / medium / large)
  - EfficientNet (B0 – B5)
  - DenseNet     (121 / 169 / 201)
  - ShuffleNet   (0.5 / 1.0 / 1.5)
  - SqueezeNet   (1.0 / 1.1)
  - HRNet        (w18 / w32 / w48 / w18_small / w18_small_v2)

Usage
-----
    from models.archs.hpe_model import HPEModel, KeypointOutput

    model = HPEModel(
        backbone_name='efficientnet',
        model_arch_type='b3',
        num_keypoints=17,
        pretrained=False,
    )
    model.eval()

    import torch
    x = torch.randn(1, 3, 256, 192)
    out = model(x)          # KeypointOutput(heatmaps=Tensor[1, 17, 64, 48])
    print(out.heatmaps.shape)
"""

import logging
from collections import namedtuple
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Local CBAM import (same package)
from models.archs.cbam import CBAM

# ---------------------------------------------------------------------------
# Public output type
# ---------------------------------------------------------------------------
KeypointOutput = namedtuple("KeypointOutput", ["heatmaps"])

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """
    Conv2d → BatchNorm2d → Activation.

    Args:
        in_channels  : Number of input channels.
        out_channels : Number of output channels.
        kernel_size  : Convolution kernel size. Default 3.
        stride       : Convolution stride. Default 1.
        padding      : Zero-padding on all sides. Default 1.
        norm_cfg     : Normalisation config dict. Default ``{'type': 'BN'}``.
        act_cfg      : Activation config dict.  Default ``{'type': 'ReLU'}``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm_cfg: Optional[Dict] = None,
        act_cfg: Optional[Dict] = None,
    ):
        super().__init__()

        norm_cfg = norm_cfg or {"type": "BN"}
        act_cfg  = act_cfg  or {"type": "ReLU"}

        for name, val in zip(
            ["in_channels", "out_channels", "kernel_size", "stride", "padding"],
            [in_channels,   out_channels,   kernel_size,   stride,   padding],
        ):
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val}")

        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding,
        )

        if norm_cfg["type"] == "BN":
            self.bn = nn.BatchNorm2d(out_channels)
        else:
            logger.warning("Normalisation type %s not recognised. Using Identity.", norm_cfg["type"])
            self.bn = nn.Identity()

        if act_cfg["type"] == "ReLU":
            self.act = nn.ReLU(inplace=True)
        elif act_cfg["type"] == "LeakyReLU":
            self.act = nn.LeakyReLU(inplace=True)
        else:
            logger.info("Activation type %s not recognised. Using Identity.", act_cfg["type"])
            self.act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class SRUpsample(nn.Module):
    """
    Super-Resolution Upsample block using sub-pixel convolution (PixelShuffle).

    Increases spatial resolution by ``scale_factor`` while keeping features
    learnable.

    Args:
        in_channels  : Number of input channels.
        out_channels : Number of output channels after upsampling.
        scale_factor : Upscaling factor. Default 2.
    """

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()

        if not all(isinstance(v, int) and v > 0 for v in [in_channels, out_channels, scale_factor]):
            raise ValueError("in_channels, out_channels, and scale_factor must be positive integers.")

        self.scale_factor = scale_factor
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * (scale_factor ** 2),
            kernel_size=3, padding=1,
        )
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.relu(x)
        return x


# ---------------------------------------------------------------------------
# HPEModel
# ---------------------------------------------------------------------------

class HPEModel(nn.Module):
    """
    Human Pose Estimation Model with plug-and-play backbone.

    Args:
        backbone_name  : One of ``'resnet50'``, ``'mobilenet_v4'``,
                         ``'efficientnet'``, ``'densenet'``, ``'shufflenet'``,
                         ``'squeezenet'``, ``'hrnet'``.
        model_arch_size: Size variant for MobileNetV4 (``'small'``/``'medium'``/``'large'``).
        model_arch_type: Sub-variant string (e.g. ``'b3'`` for EfficientNet,
                         ``'121'`` for DenseNet, ``'w32'`` for HRNet).
        num_keypoints  : Number of keypoints to predict. Default 17 (COCO).
        pretrained     : Load ImageNet-pretrained backbone weights. Default True.
        out_size       : (H, W) of the output heatmap. Default (64, 48).
        use_cbam       : Attach CBAM attention after channel_reduce. Default False.

    Returns:
        :class:`KeypointOutput` named tuple with field ``heatmaps``
        of shape ``(N, num_keypoints, out_size[0], out_size[1])``.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        model_arch_size: str = "small",
        model_arch_type: str = "b0",
        num_keypoints: int = 17,
        pretrained: bool = True,
        out_size: tuple = (64, 48),
        use_cbam: bool = False,
    ):
        super().__init__()
        self.out_size  = out_size
        self.use_cbam  = use_cbam

        logger.info(
            "Initialising HPEModel — backbone='%s', arch_size='%s', arch_type='%s', "
            "num_keypoints=%d, pretrained=%s",
            backbone_name, model_arch_size, model_arch_type, num_keypoints, pretrained,
        )

        # ------------------------------------------------------------------ #
        #  Backbone selection                                                  #
        # ------------------------------------------------------------------ #
        if backbone_name == "resnet50":
            from torchvision.models import resnet50, ResNet50_Weights
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            model = resnet50(weights=weights)
            self.backbone = nn.Sequential(*list(model.children())[:-2])
            feature_dim = 2048
            logger.info("ResNet50 backbone — feature_dim=%d", feature_dim)

        elif backbone_name == "mobilenet_v4":
            from .mobilenetv4 import (
                mobilenetv4_conv_small,
                mobilenetv4_conv_medium,
                mobilenetv4_conv_large,
            )
            builders = {
                "small":  mobilenetv4_conv_small,
                "medium": mobilenetv4_conv_medium,
                "large":  mobilenetv4_conv_large,
            }
            if model_arch_size not in builders:
                raise ValueError("model_arch_size must be 'small', 'medium', or 'large'")
            full_model = builders[model_arch_size]()
            if hasattr(full_model, "features"):
                self.backbone = full_model.features
            elif hasattr(full_model, "blocks"):
                self.backbone = full_model.blocks
            else:
                all_layers = list(full_model.children())
                self.backbone = nn.Sequential(*[
                    l for l in all_layers
                    if not isinstance(l, (nn.Linear, nn.AdaptiveAvgPool2d, nn.Flatten))
                ])
            feature_dim = 960
            logger.info("MobileNetV4 '%s' backbone — feature_dim=%d", model_arch_size, feature_dim)

        elif backbone_name.startswith("efficientnet"):
            from torchvision.models import (
                efficientnet_b0, EfficientNet_B0_Weights,
                efficientnet_b1, EfficientNet_B1_Weights,
                efficientnet_b2, EfficientNet_B2_Weights,
                efficientnet_b3, EfficientNet_B3_Weights,
                efficientnet_b4, EfficientNet_B4_Weights,
                efficientnet_b5, EfficientNet_B5_Weights,
            )
            variants = {
                "b0": (efficientnet_b0, EfficientNet_B0_Weights.DEFAULT),
                "b1": (efficientnet_b1, EfficientNet_B1_Weights.DEFAULT),
                "b2": (efficientnet_b2, EfficientNet_B2_Weights.DEFAULT),
                "b3": (efficientnet_b3, EfficientNet_B3_Weights.DEFAULT),
                "b4": (efficientnet_b4, EfficientNet_B4_Weights.DEFAULT),
                "b5": (efficientnet_b5, EfficientNet_B5_Weights.DEFAULT),
            }
            if model_arch_type not in variants:
                raise ValueError(f"model_arch_type must be one of {list(variants)}")
            builder, weights = variants[model_arch_type]
            model = builder(weights=weights if pretrained else None)
            self.backbone = model.features
            feature_dim   = model.features[-1][0].out_channels
            logger.info("EfficientNet '%s' backbone — feature_dim=%d", model_arch_type, feature_dim)

        elif backbone_name.startswith("densenet"):
            from torchvision.models import (
                densenet121, DenseNet121_Weights,
                densenet169, DenseNet169_Weights,
                densenet201, DenseNet201_Weights,
            )
            variants = {
                "121": (densenet121, DenseNet121_Weights.DEFAULT),
                "169": (densenet169, DenseNet169_Weights.DEFAULT),
                "201": (densenet201, DenseNet201_Weights.DEFAULT),
            }
            builder, weights = variants.get(model_arch_type, (densenet121, DenseNet121_Weights.DEFAULT))
            model = builder(weights=weights if pretrained else None)
            self.backbone = model.features
            feature_dim   = model.features[-1].num_features
            logger.info("DenseNet '%s' backbone — feature_dim=%d", model_arch_type, feature_dim)

        elif backbone_name.startswith("shufflenet"):
            from torchvision.models import (
                shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights,
                shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights,
                shufflenet_v2_x1_5, ShuffleNet_V2_X1_5_Weights,
            )
            variants = {
                "0.5": (shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights.DEFAULT),
                "1.0": (shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights.DEFAULT),
                "1.5": (shufflenet_v2_x1_5, ShuffleNet_V2_X1_5_Weights.DEFAULT),
            }
            builder, weights = variants.get(model_arch_type, (shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights.DEFAULT))
            model = builder(weights=weights if pretrained else None)
            all_children = list(model.children())
            self.backbone = nn.Sequential(*all_children[:-1])
            feature_dim = 1024
            logger.info("ShuffleNet '%s' backbone — feature_dim=%d", model_arch_type, feature_dim)

        elif backbone_name == "squeezenet":
            from torchvision.models import (
                squeezenet1_0, SqueezeNet1_0_Weights,
                squeezenet1_1, SqueezeNet1_1_Weights,
            )
            if model_arch_type == "1.1":
                model = squeezenet1_1(weights=SqueezeNet1_1_Weights.DEFAULT if pretrained else None)
            else:
                model = squeezenet1_0(weights=SqueezeNet1_0_Weights.DEFAULT if pretrained else None)
            self.backbone = model.features
            feature_dim = 512
            logger.info("SqueezeNet '%s' backbone — feature_dim=%d", model_arch_type, feature_dim)

        elif backbone_name.startswith("hrnet"):
            import timm
            hrnets = {
                "w18":         ("hrnet_w18",       480),
                "w32":         ("hrnet_w32",       720),
                "w48":         ("hrnet_w48",       960),
                "w18_small":   ("hrnet_w18_small", 256),
                "w18_small_v2":("hrnet_w18_small_v2", 256),
            }
            if model_arch_type not in hrnets:
                raise ValueError(f"model_arch_type must be one of {list(hrnets)}")
            model_name, feature_dim = hrnets[model_arch_type]
            self.backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)
            logger.info("HRNet '%s' backbone — feature_dim=%d", model_name, feature_dim)

        else:
            raise NotImplementedError(f"Backbone '{backbone_name}' is not implemented.")

        # ------------------------------------------------------------------ #
        #  Head                                                                #
        # ------------------------------------------------------------------ #
        self.channel_reduce = ConvBlock(feature_dim, 256)

        self.cbam: Optional[CBAM] = CBAM(channels=256, r=16) if use_cbam else None
        if use_cbam:
            logger.info("CBAM attention enabled (channels=256, r=16)")

        self.refine1 = ConvBlock(256, 128)
        self.refine2 = ConvBlock(128, 64)

        self.keypoint_head = nn.Sequential(
            SRUpsample(64, 32),
            ConvBlock(32, 32),
            SRUpsample(32, 16),
            nn.Conv2d(16, num_keypoints, kernel_size=1),
        )
        logger.info("HPEModel head initialised — num_keypoints=%d, out_size=%s", num_keypoints, out_size)

    # ---------------------------------------------------------------------- #
    #  Forward                                                                 #
    # ---------------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> KeypointOutput:
        """
        Args:
            x: Input image tensor of shape (N, C, H, W).

        Returns:
            :class:`KeypointOutput` with ``heatmaps`` of shape
            (N, num_keypoints, out_size[0], out_size[1]).
        """
        logger.debug("Input shape: %s", x.shape)

        x = self.backbone(x)

        # HRNet returns a list of multi-scale feature maps; use the first.
        if isinstance(x, list):
            logger.debug("HRNet multi-scale output — using stage 0, shape: %s", x[0].shape)
            x = x[0]

        logger.debug("After backbone: %s", x.shape)

        if x.dim() != 4:
            raise RuntimeError(
                f"Backbone output must be 4-D (N, C, H, W), got shape {x.shape}. "
                "Ensure the backbone does not include classification / pooling layers."
            )

        x = self.channel_reduce(x)
        logger.debug("After channel_reduce: %s", x.shape)

        if self.cbam is not None:
            x = self.cbam(x)
            logger.debug("After CBAM: %s", x.shape)

        x = self.refine1(x)
        logger.debug("After refine1: %s", x.shape)

        x = self.refine2(x)
        logger.debug("After refine2: %s", x.shape)

        x = self.keypoint_head(x)
        logger.debug("After keypoint_head: %s", x.shape)

        x = F.interpolate(x, size=self.out_size, mode="bilinear", align_corners=False)
        logger.debug("After interpolation to %s: %s", self.out_size, x.shape)

        x = torch.sigmoid(x)
        logger.debug("After sigmoid: %s", x.shape)

        return KeypointOutput(heatmaps=x)
