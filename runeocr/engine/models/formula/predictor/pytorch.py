from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from runeocr.engine.models._utils import predict_by_chunks
from runeocr.engine.models.preprocessor import PreProcessor
from runeocr.engine.models.utils import set_device_and_dtype
from runeocr.engine.utils.geometry import extract_crops, extract_rcrops

__all__ = ["FormulaPredictor"]


def _crop_region(page: np.ndarray, region: np.ndarray) -> np.ndarray | None:
    region = np.asarray(region, dtype=np.float32)
    if region.ndim == 1:
        crop = extract_crops(page, np.clip(region, 0, 1)[None])[0]
    else:
        crop = extract_rcrops(page, np.clip(region, 0, 1)[None], assume_horizontal=False)[0]
    return crop if crop.shape[0] >= 2 and crop.shape[1] >= 2 else None


class FormulaPredictor(nn.Module):
    def __init__(
        self,
        pre_processor: PreProcessor,
        model: nn.Module,
        chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.pre_processor = pre_processor
        self.model = model.eval()
        if chunk_size < 1:
            raise ValueError("`chunk_size` must be a positive integer")
        self.chunk_size = chunk_size

    @torch.inference_mode()
    def forward(
        self,
        crops: Sequence[np.ndarray] | Iterable[np.ndarray],
        **kwargs: Any,
    ) -> list[tuple[str, float]]:
        return predict_by_chunks(
            lambda chunk: self._predict(chunk, **kwargs), crops, self.chunk_size, self.pre_processor.batch_size
        )

    @torch.inference_mode()
    def _predict(self, crops: Sequence[np.ndarray], **kwargs: Any) -> list[tuple[str, float]]:
        if len(crops) == 0:
            return []
        if any(crop.ndim != 3 for crop in crops):
            raise ValueError("incorrect input shape: all crops are expected to be multi-channel 2D images.")
        empty = next((crop for crop in crops if not all(s > 0 for s in crop.shape)), None)
        if empty is not None:
            raise ValueError(f"incorrect input shape: crops are expected to be non-empty, got shape {empty.shape}.")

        processed_batches = self.pre_processor(list(crops))
        _params = next(self.model.parameters())
        self.model, processed_batches = set_device_and_dtype(  # type: ignore[assignment]
            self.model, processed_batches, _params.device, _params.dtype
        )
        raw = [self.model(batch, return_preds=True, **kwargs)["preds"] for batch in processed_batches]
        return [pred for batch in raw for pred in batch]

    @torch.inference_mode()
    def predict_regions(
        self,
        pages: list[np.ndarray],
        regions: list[dict[str, Any] | None],
        class_name: str = "Formula",
        **kwargs: Any,
    ) -> list[list[dict[str, Any]]]:
        crops: list[np.ndarray] = []
        meta: list[tuple[int, np.ndarray, float | None]] = []
        for p_idx, (page, region) in enumerate(zip(pages, regions)):
            region = region or {}
            scores = region.get("scores")
            for r_idx, (cls_name, box) in enumerate(zip(region.get("class_names", []), region.get("boxes", []))):
                crop = _crop_region(page, box) if cls_name == class_name else None
                if crop is not None:
                    crops.append(crop)
                    meta.append((p_idx, np.asarray(box), None if scores is None else float(scores[r_idx])))

        formulas: list[list[dict[str, Any]]] = [[] for _ in pages]
        for (p_idx, box, score), (latex, confidence) in zip(meta, self(crops, **kwargs) if crops else []):
            formulas[p_idx].append({"geometry": box, "value": latex, "confidence": confidence, "score": score})
        return formulas
