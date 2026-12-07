"""ImageNet ResNet18 stopped at layer3, with frozen batch norm.

The official encoder's SpatialSoftmax sees a 3x3 or 4x4 map and collapses to
one coordinate. Layer3 keeps a 7x7 map on a 112 crop. Frozen batch norm keeps
the ImageNet statistics from being overwritten while the state shortcut is
still easy to fit.
"""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops import FrozenBatchNorm2d
from robomimic.models.base_nets import SpatialSoftmax


def _frozen_batchnorm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            frozen.weight.copy_(child.weight.detach())
            frozen.bias.copy_(child.bias.detach())
            frozen.running_mean.copy_(child.running_mean.detach())
            frozen.running_var.copy_(child.running_var.detach())
            setattr(module, name, frozen)
        else:
            _frozen_batchnorm(child)
    return module


class ImageNetLayer3(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.conv1 = net.conv1
        self.bn1 = FrozenBatchNorm2d(net.bn1.num_features, eps=net.bn1.eps)
        self.bn1.weight.copy_(net.bn1.weight.detach())
        self.bn1.bias.copy_(net.bn1.bias.detach())
        self.bn1.running_mean.copy_(net.bn1.running_mean.detach())
        self.bn1.running_var.copy_(net.bn1.running_var.detach())
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = _frozen_batchnorm(net.layer1)
        self.layer2 = _frozen_batchnorm(net.layer2)
        self.layer3 = _frozen_batchnorm(net.layer3)
        self.register_buffer(
            "imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, inputs):
        # The policy normalizer maps RGB from [0, 1] to [-1, 1].
        image = (inputs * 0.5 + 0.5 - self.imagenet_mean) / self.imagenet_std
        hidden = self.maxpool(self.relu(self.bn1(self.conv1(image))))
        return self.layer3(self.layer2(self.layer1(hidden)))


def install_layer3_encoder(policy):
    """Replace each camera tower after the policy has built its 64-d heads."""
    encoder = policy.obs_encoder
    for name, core in encoder.obs_nets.items():
        if core is None or not hasattr(core, "backbone"):
            continue
        linear = core.nets[-1]
        if linear.in_features != 64 or linear.out_features != 64:
            raise RuntimeError(f"{name} projection is no longer 64 to 64")
        projection = nn.Linear(64, 64)
        projection.load_state_dict(linear.state_dict())
        backbone = ImageNetLayer3()
        crop = encoder.obs_randomizers[name]
        with torch.no_grad():
            features = backbone(torch.zeros(1, 3, crop.crop_height, crop.crop_width))
        if features.shape[1] != 256 or min(features.shape[-2:]) < 7:
            raise RuntimeError(f"{name} layer3 map is {tuple(features.shape)}")
        del core.nets
        del core.backbone
        del core.pool
        core.backbone = backbone
        core.pool = SpatialSoftmax(
            input_shape=[256, int(features.shape[-2]), int(features.shape[-1])],
            num_kp=32,
        )
        core.nets = nn.Sequential(
            core.backbone, core.pool, nn.Flatten(start_dim=1), projection
        )
    return policy


def apply_saved_vision(policy, config):
    if config.get("vision_variant") == "layer3_imagenet_frozen_bn":
        install_layer3_encoder(policy)
    return policy
