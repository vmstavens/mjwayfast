"""RGB-D TravNet: dual ResNet-18 encoders, multiscale fusion and skip decoder.

Written from the paper architecture, not copied from the authors' repository.
Pretrained RGB weights are loaded only from an explicitly supplied local file.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, incoming, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(incoming, channels, 1, stride, bias=False), nn.BatchNorm2d(channels)
            )
            if stride != 1 or incoming != channels
            else None
        )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        result = self.relu(self.bn1(self.conv1(x)))
        result = self.bn2(self.conv2(result))
        return self.relu(result + identity)


class Encoder(nn.Module):
    def __init__(self, incoming):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self.layer(64, 64, 1)
        self.layer2 = self.layer(64, 128, 2)
        self.layer3 = self.layer(128, 256, 2)
        self.layer4 = self.layer(256, 512, 2)

    @staticmethod
    def layer(incoming, channels, stride):
        return nn.Sequential(BasicBlock(incoming, channels, stride), BasicBlock(channels, channels))

    def stem(self, image):
        return self.relu(self.bn1(self.conv1(image)))


def conv_block(incoming, outgoing):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
        nn.BatchNorm2d(outgoing),
        nn.ReLU(inplace=True),
        nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
        nn.BatchNorm2d(outgoing),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.up = nn.ConvTranspose2d(incoming, outgoing, 2, 2)
        self.fuse = conv_block(skip + outgoing, outgoing)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], 1))


class TravNet(nn.Module):
    def __init__(self, imagenet_weights=None):
        super().__init__()
        self.rgb = Encoder(3)
        self.depth = Encoder(1)
        self.bottleneck = conv_block(512, 512)
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(512, 256, 256),
                DecoderBlock(256, 128, 128),
                DecoderBlock(128, 64, 64),
                DecoderBlock(64, 64, 64),
            ]
        )
        self.output = nn.Conv2d(64, 1, 1)
        if imagenet_weights is not None:
            state = torch.load(imagenet_weights, map_location="cpu", weights_only=True)
            state = {key: value for key, value in state.items() if not key.startswith("fc.")}
            self.rgb.load_state_dict(state, strict=True)

    def forward(self, rgb, depth):
        size = rgb.shape[-2:]
        rgb, depth = self.rgb.stem(rgb), self.depth.stem(depth)
        rgb = rgb + depth
        skips = [rgb]
        rgb, depth = self.rgb.maxpool(rgb), self.depth.maxpool(depth)
        for name in ["layer1", "layer2", "layer3", "layer4"]:
            depth = getattr(self.depth, name)(depth)
            rgb = getattr(self.rgb, name)(rgb) + depth
            skips.append(rgb)
        x = self.bottleneck(skips[-1])
        for block, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            x = block(x, skip)
        return torch.sigmoid(
            F.interpolate(self.output(x), size=size, mode="bilinear", align_corners=False)
        )


def tensors(rgb, depth):
    rgb = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    depth = torch.from_numpy(np.ascontiguousarray(depth)).float().unsqueeze(0)
    depth = torch.nan_to_num(depth, nan=0, posinf=0, neginf=0).clamp(0, 5) / 5
    return (rgb - mean) / std, depth


def weighted_masked_loss(prediction, label, mask, weights):
    """Paper weighted masked L1, normalized by ALL image pixels, not mask area."""
    bins = (label * 5).long().clamp(0, 4)
    return (abs(prediction - label) * mask * weights[bins]).mean()


def load_checkpoint(path, device="cpu"):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}; train explicitly before learned navigation"
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("architecture") != "rgbd-resnet18-v1"
    ):
        raise ValueError("Unsupported checkpoint architecture/version")
    if checkpoint.get("trained_epochs", 0) < 1:
        raise ValueError("Learned navigation requires a checkpoint with completed training epochs")
    model = TravNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), checkpoint


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        self.model, self.metadata = load_checkpoint(checkpoint, self.device)

    @torch.inference_mode()
    def __call__(self, rgb, depth):
        image, distance = tensors(rgb, depth)
        return (
            self.model(image[None].to(self.device), distance[None].to(self.device))[0, 0]
            .cpu()
            .numpy()
        )
