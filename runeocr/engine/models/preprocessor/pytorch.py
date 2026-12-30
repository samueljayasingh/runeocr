import math
from typing import Any, overload

import numpy as np
import torch
from torch import nn
from torchvision.transforms import functional as F
from torchvision.transforms import transforms as T

from runeocr.engine.transforms import Resize
from runeocr.engine.utils import Sample

__all__ = ["PreProcessor"]


def _torch_compatible(x: np.ndarray) -> np.ndarray:
    if not x.flags.writeable or any(stride < 0 for stride in x.strides):
        return x.copy()
    return np.ascontiguousarray(x)


class PreProcessor(nn.Module):
    def __init__(
        self,
        output_size: tuple[int, int],
        batch_size: int,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (1.0, 1.0, 1.0),
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize: T.Resize = Resize(output_size, **kwargs)
        self.normalize = T.Normalize(mean, std)

    @overload
    def batch_inputs(
        self,
        samples: list[torch.Tensor],
    ) -> list[torch.Tensor]: ...

    @overload
    def batch_inputs(
        self,
        samples: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]: ...

    def batch_inputs(
        self, samples: list[torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        num_batches = int(math.ceil(len(samples) / self.batch_size))

        if isinstance(samples[0], tuple):
            imgs, masks = zip(*samples)

            img_batches = [
                torch.stack(imgs[idx * self.batch_size : min((idx + 1) * self.batch_size, len(imgs))], dim=0)
                for idx in range(num_batches)
            ]

            mask_batches = [
                torch.stack(masks[idx * self.batch_size : min((idx + 1) * self.batch_size, len(masks))], dim=0)
                for idx in range(num_batches)
            ]

            return img_batches, mask_batches

        return [
            torch.stack(
                samples[idx * self.batch_size : min((idx + 1) * self.batch_size, len(samples))],
                dim=0,
            )
            for idx in range(num_batches)
        ]

    def sample_transforms(self, x: np.ndarray) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise AssertionError("expected list of 3D Tensors")
        if x.dtype not in (np.uint8, np.float32, np.float16):
            raise TypeError("unsupported data type for numpy.ndarray")
        tensor = torch.from_numpy(_torch_compatible(x)).permute(2, 0, 1)
        if self.resize.return_padding_mask:
            sample = self.resize(Sample(image=tensor))
            tensor, mask = sample.image, sample.mask
        else:
            tensor = self.resize(Sample(image=tensor)).image
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(dtype=torch.float32).div(255)
        else:
            tensor = tensor.to(dtype=torch.float32)

        return (tensor, mask) if self.resize.return_padding_mask else tensor

    def __call__(
        self, x: np.ndarray | list[np.ndarray]
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        if isinstance(x, np.ndarray):
            if x.ndim != 4:
                raise AssertionError("expected 4D Tensor")
            if x.dtype not in (np.uint8, np.float32, np.float16):
                raise TypeError("unsupported data type for numpy.ndarray")
            tensor = torch.from_numpy(_torch_compatible(x)).permute(0, 3, 1, 2)

            if tensor.shape[-2] != self.resize.size[0] or tensor.shape[-1] != self.resize.size[1]:
                tensor = F.resize(
                    tensor, self.resize.size, interpolation=self.resize.interpolation, antialias=self.resize.antialias
                )
            if tensor.dtype == torch.uint8:
                tensor = tensor.to(dtype=torch.float32).div(255)
            else:
                tensor = tensor.to(dtype=torch.float32)
            img_batches = [tensor]

            if self.resize.return_padding_mask:
                h, w = self.resize.size
                mask = torch.ones((x.shape[0], h, w), dtype=torch.bool)
                mask_batches = [mask]

        elif isinstance(x, list) and all(isinstance(sample, np.ndarray) for sample in x):
            samples: Any = [self.sample_transforms(sample) for sample in x]
            if self.resize.return_padding_mask:
                img_batches, mask_batches = self.batch_inputs(samples)
            else:
                img_batches = self.batch_inputs(samples)
        else:
            raise TypeError(f"invalid input type: {type(x)}")

        img_batches = [self.normalize(batch) for batch in img_batches]
        if self.resize.return_padding_mask:
            return img_batches, mask_batches
        return img_batches
