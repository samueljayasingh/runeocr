from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import nn

from runeocr.engine.models._utils import merge_columns, predict_by_chunks
from runeocr.engine.models.preprocessor import PreProcessor
from runeocr.engine.models.utils import set_device_and_dtype

__all__ = ["OrientationPredictor"]


class OrientationPredictor(nn.Module):
    def __init__(
        self,
        pre_processor: PreProcessor | None,
        model: nn.Module | None,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        if chunk_size < 1:
            raise ValueError("`chunk_size` must be a positive integer")
        self.chunk_size = chunk_size
        self.pre_processor = pre_processor if isinstance(pre_processor, PreProcessor) else None
        self.model = model.eval() if isinstance(model, nn.Module) else None

    @torch.inference_mode()
    def forward(
        self,
        inputs: Sequence[np.ndarray] | Iterable[np.ndarray],
    ) -> list[list[int] | list[float]]:
        batch_size = self.pre_processor.batch_size if self.pre_processor is not None else 1
        return predict_by_chunks(self._predict, inputs, self.chunk_size, batch_size, merge=merge_columns)

    @torch.inference_mode()
    def _predict(
        self,
        inputs: list[np.ndarray],
    ) -> list[list[int] | list[float]]:
        if len(inputs) == 0:
            return [[], [], []]

        if any(input.ndim != 3 for input in inputs):
            raise ValueError("incorrect input shape: all inputs are expected to be multi-channel 2D images.")

        if self.model is None or self.pre_processor is None:
            return [[0] * len(inputs), [0] * len(inputs), [1.0] * len(inputs)]

        processed_batches = self.pre_processor(inputs)
        _params = next(self.model.parameters())
        self.model, processed_batches = set_device_and_dtype(  # type: ignore[assignment]
            self.model, processed_batches, _params.device, _params.dtype
        )
        predicted_batches = [self.model(batch) for batch in processed_batches]
        probs = [
            torch.max(torch.softmax(batch.float(), dim=1), dim=1).values.cpu().detach().numpy()
            for batch in predicted_batches
        ]
        predicted_batches = [out_batch.argmax(dim=1).cpu().detach().numpy() for out_batch in predicted_batches]

        class_idxs = [int(pred) for batch in predicted_batches for pred in batch]
        classes = [int(self.model.cfg["classes"][idx]) for idx in class_idxs]  # type: ignore
        confs = [round(float(p), 2) for prob in probs for p in prob]

        return [class_idxs, classes, confs]
