import cv2
import numpy as np

from runeocr.engine.utils.repr import NestedObject

__all__ = ["DetectionPostProcessor"]


class DetectionPostProcessor(NestedObject):
    def __init__(self, box_thresh: float = 0.5, bin_thresh: float = 0.5, assume_straight_pages: bool = True) -> None:
        self.box_thresh = box_thresh
        self.bin_thresh = bin_thresh
        self.assume_straight_pages = assume_straight_pages
        self._opening_kernel: np.ndarray = np.ones((3, 3), dtype=np.uint8)

    def extra_repr(self) -> str:
        return f"bin_thresh={self.bin_thresh}, box_thresh={self.box_thresh}"

    @staticmethod
    def box_score(pred: np.ndarray, points: np.ndarray, assume_straight_pages: bool = True) -> float:
        h, w = pred.shape[:2]

        if assume_straight_pages:
            xmin = np.clip(np.floor(points[:, 0].min()).astype(np.int32), 0, w - 1)
            xmax = np.clip(np.ceil(points[:, 0].max()).astype(np.int32), 0, w - 1)
            ymin = np.clip(np.floor(points[:, 1].min()).astype(np.int32), 0, h - 1)
            ymax = np.clip(np.ceil(points[:, 1].max()).astype(np.int32), 0, h - 1)
            return pred[ymin : ymax + 1, xmin : xmax + 1].mean()

        else:
            pts: np.ndarray = points.reshape((-1, 2)).astype(np.int32)
            xmin = np.clip(pts[:, 0].min(), 0, w - 1)
            xmax = np.clip(pts[:, 0].max(), 0, w - 1)
            ymin = np.clip(pts[:, 1].min(), 0, h - 1)
            ymax = np.clip(pts[:, 1].max(), 0, h - 1)
            mask: np.ndarray = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
            cv2.fillPoly(mask, [pts - np.array([[xmin, ymin]], dtype=np.int32)], 1)
            vals = pred[ymin : ymax + 1, xmin : xmax + 1][mask.astype(bool)]
            return float(vals.mean()) if vals.size > 0 else 0.0

    def bitmap_to_boxes(
        self,
        pred: np.ndarray,
        bitmap: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def _process_sample(self, proba_map: np.ndarray) -> list[np.ndarray]:
        return [
            self.bitmap_to_boxes(
                proba_map[..., idx],
                cv2.morphologyEx(
                    (proba_map[..., idx] >= self.bin_thresh).astype(np.uint8),
                    cv2.MORPH_OPEN,
                    self._opening_kernel,
                ),
            )
            for idx in range(proba_map.shape[-1])
        ]

    def __call__(
        self,
        proba_map,
    ) -> list[list[np.ndarray]]:
        if proba_map.ndim != 4:
            raise AssertionError(f"arg `proba_map` is expected to be 4-dimensional, got {proba_map.ndim}.")
        return [self._process_sample(sample) for sample in proba_map]
