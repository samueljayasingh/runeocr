# Credits: architecture adapted from "Rewrite the Stars" (https://github.com/ma-xu/Rewrite-the-Stars) as
# used by TableCenterNet (https://github.com/dreamy-xay/TableCenterNet).

from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn.init import trunc_normal_

from runeocr.engine.datasets import VOCABS

from ...modules.layers import DropPath
from ...utils import load_pretrained_params

__all__ = ["StarNet", "starnet_s3"]


default_cfgs: dict[str, dict[str, Any]] = {
    "starnet_s3": {
        "mean": (0.694, 0.695, 0.693),
        "std": (0.299, 0.296, 0.301),
        "input_shape": (3, 32, 32),
        "classes": list(VOCABS["french"]),
        "url": "starnet_s3-a413415c.pt",
    },
}


class ConvBN(nn.Sequential):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        with_bn: bool = True,
    ):
        super().__init__()
        self.add_module("conv", nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
        if with_bn:
            bn = nn.BatchNorm2d(out_planes, momentum=0.1)
            nn.init.constant_(bn.weight, 1)
            nn.init.constant_(bn.bias, 0)
            self.add_module("bn", bn)


class Block(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, 3, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, 3, groups=dim, with_bn=False)
        self.act = nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        return identity + self.drop_path(x)


class StarNet(nn.Sequential):
    def __init__(
        self,
        base_dim: int = 32,
        depths: tuple[int, int, int, int] = (2, 2, 8, 4),
        mlp_ratio: int = 4,
        drop_path_rate: float = 0.0,
        stem_dim: int = 32,
        num_classes: int = 1000,
        include_top: bool = True,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        stem = nn.Sequential(ConvBN(3, stem_dim, kernel_size=3, stride=2, padding=1), nn.ReLU6())
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        channels = [stem_dim]
        stages: list[nn.Module] = []
        in_channel = stem_dim
        cur = 0
        for i_layer, depth in enumerate(depths):
            embed_dim = base_dim * 2**i_layer
            channels.append(embed_dim)
            down_sampler = ConvBN(in_channel, embed_dim, 3, 2, 1)
            in_channel = embed_dim
            blocks = [Block(in_channel, mlp_ratio, dpr[cur + i]) for i in range(depth)]
            cur += depth
            stages.append(nn.Sequential(down_sampler, *blocks))

        _layers: list[nn.Module] = [stem, *stages]
        if include_top:
            _layers.append(
                nn.Sequential(
                    nn.BatchNorm2d(in_channel, momentum=0.1),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(1),
                    nn.Linear(in_channel, num_classes),
                )
            )

        super().__init__(*_layers)
        self.channels = channels
        self.cfg = cfg

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        load_pretrained_params(self, path_or_url, **kwargs)


def _starnet(
    arch: str,
    pretrained: bool,
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> StarNet:
    kwargs["num_classes"] = kwargs.get("num_classes", len(default_cfgs[arch]["classes"]))
    kwargs["classes"] = kwargs.get("classes", default_cfgs[arch]["classes"])

    _cfg = deepcopy(default_cfgs[arch])
    _cfg["num_classes"] = kwargs["num_classes"]
    _cfg["classes"] = kwargs["classes"]
    kwargs.pop("classes")

    model = StarNet(**kwargs)
    if pretrained:
        _ignore_keys = ignore_keys if kwargs["num_classes"] != len(default_cfgs[arch]["classes"]) else None
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=_ignore_keys)

    model.cfg = _cfg

    return model


def starnet_s3(pretrained: bool = False, **kwargs: Any) -> StarNet:
    return _starnet("starnet_s3", pretrained, ignore_keys=["5.3.weight", "5.3.bias"], **kwargs)
