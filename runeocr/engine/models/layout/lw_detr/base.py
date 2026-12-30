from typing import Any

import cv2
import numpy as np

from runeocr.engine.models.core import BaseModel
from runeocr.engine.utils import order_points

__all__ = ["_LWDETR", "LWDETRPostProcessor"]


class LWDETRPostProcessor:
    def __init__(
        self,
        num_classes: int,
        score_thresh: float = 0.5,
        iou_thresh: float = 0.5,
        topk: int = 300,
        assume_straight_pages: bool = True,
    ):
        self.num_classes = num_classes
        self.score_thresh = score_thresh
        self.iou_thresh = iou_thresh
        self.topk = topk
        self.assume_straight_pages = assume_straight_pages

    def _decode_boxes(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        sin, cos = boxes[:, 4], boxes[:, 5]

        angles = np.arctan2(sin, cos)

        polys = []
        for i in range(len(boxes)):
            rect = ((float(cx[i]), float(cy[i])), (float(w[i]), float(h[i])), float(np.degrees(angles[i])))

            poly = order_points(cv2.boxPoints(rect))
            polys.append(poly)

        return np.asarray(polys, dtype=np.float32), angles

    def _iou(self, poly1: np.ndarray, poly2: np.ndarray) -> float:
        inter = cv2.intersectConvexConvex(
            poly1.astype(np.float32),
            poly2.astype(np.float32),
        )[0]

        if inter <= 0:
            return 0.0

        area1 = cv2.contourArea(poly1)
        area2 = cv2.contourArea(poly2)

        return inter / (area1 + area2 - inter + 1e-6)

    def _nms(self, polys: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> list[int]:
        if len(polys) == 0:
            return []

        keep: list[int] = []

        for cls in np.unique(labels):
            cls_idxs = np.where(labels == cls)[0]
            if len(cls_idxs) == 0:
                continue

            cls_scores = scores[cls_idxs]
            cls_polys = polys[cls_idxs]

            order = np.argsort(cls_scores)[::-1]
            cls_idxs = cls_idxs[order]
            cls_polys = cls_polys[order]
            cls_scores = cls_scores[order]

            suppressed = np.zeros(len(cls_idxs), dtype=bool)

            for i in range(len(cls_idxs)):
                if suppressed[i]:
                    continue

                keep.append(cls_idxs[i])

                for j in range(i + 1, len(cls_idxs)):
                    if suppressed[j]:
                        continue

                    iou = self._iou(cls_polys[i], cls_polys[j])
                    if iou >= self.iou_thresh:
                        suppressed[j] = True
        return keep

    def __call__(self, logits: np.ndarray, boxes: np.ndarray) -> list[tuple[list[int], np.ndarray, list[float]]]:
        logits = np.asarray(logits)
        boxes = np.asarray(boxes)

        results: list[tuple[list[int], np.ndarray, list[float]]] = []

        for b in range(boxes.shape[0]):
            prob = 1.0 / (1.0 + np.exp(-logits[b]))
            num_classes = prob.shape[-1]

            flat_prob = prob.reshape(-1)
            topk = min(self.topk, flat_prob.size) if self.topk is not None else flat_prob.size
            topk_idxs = np.argsort(flat_prob)[::-1][:topk]

            scores_b = flat_prob[topk_idxs]
            labels_b = topk_idxs % num_classes
            query_idxs = topk_idxs // num_classes
            bboxes = boxes[b][query_idxs]

            mask = scores_b > self.score_thresh

            bboxes = bboxes[mask]
            scores_b = scores_b[mask]
            labels_b = labels_b[mask]

            polys, _ = (
                self._decode_boxes(bboxes)
                if len(bboxes) > 0
                else (
                    np.zeros((0, 4, 2), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                )
            )

            keep = self._nms(polys, scores_b, labels_b) if len(polys) > 0 else []

            final_labels = []
            final_boxes = []
            final_scores = []

            for idx in keep:
                poly = polys[idx].reshape(-1).tolist()
                if self.assume_straight_pages:
                    x_coords = poly[0::2]
                    y_coords = poly[1::2]
                    xmin, xmax = min(x_coords), max(x_coords)
                    ymin, ymax = min(y_coords), max(y_coords)
                    final_boxes.append([xmin, ymin, xmax, ymax])
                else:
                    final_boxes.append(poly)

                final_labels.append(int(labels_b[idx]))
                final_scores.append(float(scores_b[idx]))

            final_boxes_arr = (
                np.asarray(final_boxes, dtype=np.float32).reshape(-1, 4, 2)
                if not self.assume_straight_pages
                else np.asarray(final_boxes, dtype=np.float32).reshape(-1, 4)
            ).clip(0, 1)

            results.append((
                final_labels,
                final_boxes_arr,
                final_scores,
            ))

        return results


class _LWDETR(BaseModel):
    def build_target(
        self,
        target: list[dict[str, np.ndarray]],
        class_names: list[str],
    ) -> list[dict[str, Any]]:
        targets = []
        class_to_id = {name: i for i, name in enumerate(class_names)}

        def _quad_to_obb(poly: np.ndarray):
            poly = np.asarray(poly, dtype=np.float32)

            cx, cy = np.mean(poly, axis=0)

            edges = np.stack([
                poly[1] - poly[0],
                poly[2] - poly[1],
                poly[3] - poly[2],
                poly[0] - poly[3],
            ])

            lengths = np.linalg.norm(edges, axis=1)
            i = np.argmax(lengths)
            dx, dy = edges[i]

            theta = np.arctan2(dy, dx)

            w = np.mean([lengths[i], lengths[(i + 2) % 4]])
            h = np.mean([lengths[(i + 1) % 4], lengths[(i + 3) % 4]])

            sin_t = np.sin(theta)
            cos_t = np.cos(theta)
            norm = np.sqrt(sin_t**2 + cos_t**2) + 1e-8

            return np.array(
                [cx, cy, w, h, sin_t / norm, cos_t / norm],
                dtype=np.float32,
            )

        def to_quad(box: np.ndarray):
            box = np.asarray(box, dtype=np.float32)
            if box.shape == (4,):
                x1, y1, x2, y2 = box
                return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            if box.shape == (4, 2):
                return box.astype(np.float32)
            raise ValueError(f"Unsupported box shape: {box.shape}")  # pragma: no cover

        for sample in target:
            boxes_all = []
            labels_all = []

            for class_name, boxes in sample.items():
                if class_name not in class_to_id:
                    raise ValueError(f"Unknown class name: {class_name}")  # pragma: no cover

                cls_id = class_to_id[class_name]
                boxes = np.asarray(boxes)

                if boxes.ndim == 1:
                    boxes = boxes[None, :]

                for box in boxes:
                    poly = to_quad(box)
                    obb = _quad_to_obb(poly)

                    if obb[2] <= 1e-5 or obb[3] <= 1e-5:
                        continue

                    boxes_all.append(obb)
                    labels_all.append(cls_id)

            targets.append({
                "boxes": np.asarray(boxes_all, dtype=np.float32) if boxes_all else np.zeros((0, 6), dtype=np.float32),
                "labels": np.asarray(labels_all, dtype=np.int64),
            })

        return targets
