import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FeatureExtractor(nn.Module):
    def __init__(self, submodule, extracted_layers):
        super().__init__()
        self.submodule = submodule
        self.extracted_layers = extracted_layers

    def forward(self, data):
        x = data
        for name, module in self.submodule._modules.items():
            if len(module._modules.items()) != 0:
                for name2, module2 in module._modules.items():
                    x = module2(x)
            else:
                x = module(x)
        return x


class CNNNet(nn.Module):
    """ResNet-based 2D/3D CNN for valence/arousal regression.

    The input produced by BatchProcessor4D has shape (N, C, D, H, W).
    For D=1 a 2D ResNet18/34 is used; for D>1 a 3D R3D-18 is used.
    """

    def __init__(
        self,
        num_classes,
        depth,
        data_size,
        emb_name=[],
        pretrain_weight=None,
        in_channels=3,
    ):
        super().__init__()
        self.depth = depth
        self.data_size = data_size
        self.in_channels = in_channels
        self.temporal_depth = int(data_size.get("depth", 1))
        self.is_3d = self.temporal_depth > 1
        self.pretrained = False
        pretrain_name = str(pretrain_weight).lower() if pretrain_weight else ""

        if self.is_3d:
            if depth != 18:
                raise ValueError("For 3D input only R3D-18 (depth=18) is supported")
            backbone = models.video.r3d_18(weights=None)
            if pretrain_name in (
                "kinetics",
                "kinetics400",
                "kinetics400_v1",
                "r3d",
                "r3d_18",
                "true",
            ):
                try:
                    backbone = models.video.r3d_18(
                        weights=models.video.R3D_18_Weights.KINETICS400_V1
                    )
                    self.pretrained = True
                except Exception as exc:
                    print("Warning: cannot load Kinetics weights:", exc)
            elif pretrain_weight and os.path.exists(str(pretrain_weight)):
                try:
                    state = torch.load(str(pretrain_weight), map_location="cpu")
                    backbone.load_state_dict(state, strict=False)
                    self.pretrained = True
                except Exception as exc:
                    print("Warning: cannot load pre-trained weights:", exc)

            if in_channels != 3:
                backbone.stem[0] = nn.Conv3d(
                    in_channels,
                    backbone.stem[0].out_channels,
                    kernel_size=backbone.stem[0].kernel_size,
                    stride=backbone.stem[0].stride,
                    padding=backbone.stem[0].padding,
                    bias=False,
                )
        else:
            if depth == 18:
                backbone = models.resnet18(weights=None)
                imagenet_weights = models.ResNet18_Weights.IMAGENET1K_V1
            elif depth == 34:
                backbone = models.resnet34(weights=None)
                imagenet_weights = models.ResNet34_Weights.IMAGENET1K_V1
            else:
                raise ValueError(f"Unsupported ResNet depth: {depth}")

            if pretrain_name in ("imagenet", "imagenet1k", "true"):
                try:
                    backbone = (
                        models.resnet18(weights=imagenet_weights)
                        if depth == 18
                        else models.resnet34(weights=imagenet_weights)
                    )
                    self.pretrained = True
                except Exception as exc:
                    print("Warning: cannot load ImageNet weights:", exc)
            elif pretrain_weight and os.path.exists(str(pretrain_weight)):
                try:
                    state = torch.load(str(pretrain_weight), map_location="cpu")
                    backbone.load_state_dict(state, strict=False)
                    self.pretrained = True
                except Exception as exc:
                    print("Warning: cannot load pre-trained weights:", exc)

            if in_channels != 3:
                backbone.conv1 = nn.Conv2d(
                    in_channels,
                    backbone.conv1.out_channels,
                    kernel_size=backbone.conv1.kernel_size,
                    stride=backbone.conv1.stride,
                    padding=backbone.conv1.padding,
                    bias=False,
                )

        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.net = backbone

    def forward(self, data):
        # getattr keeps checkpoints saved by the 2D-only version of this class
        # loadable after the 3D branch was added.
        if getattr(self, "is_3d", False):
            if data.dim() != 5:
                raise ValueError("3D CNN expects input with shape (N, C, D, H, W)")
            return self.net(data)
        if data.dim() == 5:
            if data.size(2) == 1:
                data = data.squeeze(2)
            else:
                raise NotImplementedError(
                    "This model is for 2D images; set preproc.data_frame.depth=1 "
                    "or use the 3D branch"
                )
        return self.net(data)
