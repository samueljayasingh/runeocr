from collections import Counter

import numpy as np
from anyascii import anyascii
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment
from shapely import STRtree, area, convex_hull, intersection, is_valid, polygons

__all__ = [
    "TextMatch",
    "box_iou",
    "polygon_iou",
    "nms",
    "LocalizationConfusion",
    "OCRMetric",
    "DetectionMetric",
    "ObjectDetectionMetric",
    "TableCellMetric",
    "FormulaMetric",
]


def string_match(word1: str, word2: str) -> tuple[bool, bool, bool, bool]:
    raw_match = word1 == word2
    caseless_match = word1.lower() == word2.lower()
    anyascii_match = anyascii(word1) == anyascii(word2)

    unicase_match = anyascii(word1).lower() == anyascii(word2).lower()

    return raw_match, caseless_match, anyascii_match, unicase_match


class TextMatch:
    def __init__(self) -> None:
        self.reset()

    def update(
        self,
        gt: list[str],
        pred: list[str],
    ) -> None:
        if len(gt) != len(pred):
            raise AssertionError("prediction size does not match with ground-truth labels size")

        for gt_word, pred_word in zip(gt, pred):
            _raw, _caseless, _anyascii, _unicase = string_match(gt_word, pred_word)
            self.raw += int(_raw)
            self.caseless += int(_caseless)
            self.anyascii += int(_anyascii)
            self.unicase += int(_unicase)

        self.total += len(gt)

    def summary(self) -> dict[str, float]:
        if self.total == 0:
            raise AssertionError("you need to update the metric before getting the summary")

        return dict(
            raw=self.raw / self.total,
            caseless=self.caseless / self.total,
            anyascii=self.anyascii / self.total,
            unicase=self.unicase / self.total,
        )

    def reset(self) -> None:
        self.raw = 0
        self.caseless = 0
        self.anyascii = 0
        self.unicase = 0
        self.total = 0


def box_iou(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    iou_mat: np.ndarray = np.zeros((boxes_1.shape[0], boxes_2.shape[0]), dtype=np.float32)

    if boxes_1.shape[0] > 0 and boxes_2.shape[0] > 0:
        l1, t1, r1, b1 = np.split(boxes_1, 4, axis=1)
        l2, t2, r2, b2 = np.split(boxes_2, 4, axis=1)

        left = np.maximum(l1, l2.T)
        top = np.maximum(t1, t2.T)
        right = np.minimum(r1, r2.T)
        bot = np.minimum(b1, b2.T)

        intersection = np.clip(right - left, 0, np.inf) * np.clip(bot - top, 0, np.inf)
        union = (r1 - l1) * (b1 - t1) + ((r2 - l2) * (b2 - t2)).T - intersection
        iou_mat = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

    return iou_mat


def _check_gt_polygons(polys: np.ndarray) -> None:
    if polys.ndim != 3 or polys.shape[0] == 0:
        return
    geoms = polygons(polys)
    crossed = np.flatnonzero(~is_valid(geoms) & (area(convex_hull(geoms)) > 0))
    if crossed.size > 0:
        raise ValueError(
            f"Ground truth boxes at indices {crossed.tolist()} are self-intersecting "
            "(points not in TL, TR, BR, BL order); please fix the annotations."
        )


def polygon_iou(polys_1: np.ndarray, polys_2: np.ndarray) -> np.ndarray:
    if polys_1.ndim != 3 or polys_2.ndim != 3:
        raise AssertionError("expects boxes to be in format (N, 4, 2)")

    n, m = polys_1.shape[0], polys_2.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)

    geoms_1 = polygons(polys_1)
    geoms_2 = polygons(polys_2)

    iou_mat = np.zeros((n, m), dtype=np.float32)
    idcs_1, idcs_2 = STRtree(geoms_2).query(geoms_1)
    if idcs_1.size > 0:
        intersections = area(intersection(geoms_1[idcs_1], geoms_2[idcs_2]))
        unions = area(geoms_1)[idcs_1] + area(geoms_2)[idcs_2] - intersections
        iou_mat[idcs_1, idcs_2] = np.divide(intersections, unions, out=np.zeros_like(intersections), where=unions > 0)
    return iou_mat


def nms(boxes: np.ndarray, thresh: float = 0.5) -> list[int]:
    # Perform non-max suppression, borrowed from <https://github.com/rbgirshick/fast-rcnn>`_.
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    scores = boxes[:, 4]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        ovr = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class LocalizationConfusion:
    def __init__(
        self,
        iou_thresh: float = 0.5,
        use_polygons: bool = False,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.use_polygons = use_polygons
        self.reset()

    def update(self, gts: np.ndarray, preds: np.ndarray) -> None:
        if self.use_polygons:
            _check_gt_polygons(gts)
        if gts.shape[0] > 0 and preds.shape[0] > 0:
            if self.use_polygons:
                iou_mat = polygon_iou(gts, preds)
            else:
                iou_mat = box_iou(gts, preds)
            self.tot_iou += float(iou_mat.max(axis=0).sum())

            gt_indices, pred_indices = linear_sum_assignment(-iou_mat)
            self.matches += int((iou_mat[gt_indices, pred_indices] >= self.iou_thresh).sum())

        self.num_gts += gts.shape[0]
        self.num_preds += preds.shape[0]

    def summary(self) -> tuple[float | None, float | None, float | None]:
        recall = self.matches / self.num_gts if self.num_gts > 0 else None

        precision = self.matches / self.num_preds if self.num_preds > 0 else None

        mean_iou = round(self.tot_iou / self.num_preds, 2) if self.num_preds > 0 else None

        return recall, precision, mean_iou

    def reset(self) -> None:
        self.num_gts = 0
        self.num_preds = 0
        self.matches = 0
        self.tot_iou = 0.0


class TableCellMetric:
    def __init__(
        self,
        iou_thresh: float = 0.5,
        use_polygons: bool = False,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.use_polygons = use_polygons
        self.reset()

    def update(
        self,
        gt_cells: np.ndarray,
        gt_logic: np.ndarray,
        pred_cells: np.ndarray,
        pred_logic: np.ndarray,
    ) -> None:
        if self.use_polygons:
            _check_gt_polygons(gt_cells)
        self.num_gts += gt_cells.shape[0]
        self.num_preds += pred_cells.shape[0]
        if gt_cells.shape[0] == 0 or pred_cells.shape[0] == 0:
            return

        if self.use_polygons:
            iou_mat = polygon_iou(gt_cells, pred_cells)
        else:
            iou_mat = box_iou(gt_cells, pred_cells)
        gt_idx, pred_idx = linear_sum_assignment(-iou_mat)
        for gi, pi in zip(gt_idx, pred_idx):
            if iou_mat[gi, pi] >= self.iou_thresh:
                self.matches += 1
                if np.array_equal(np.asarray(gt_logic[gi]), np.asarray(pred_logic[pi])):
                    self.struct_matches += 1

    def summary(self) -> dict[str, float | None]:
        recall = self.matches / self.num_gts if self.num_gts > 0 else None
        precision = self.matches / self.num_preds if self.num_preds > 0 else None
        f1 = None
        if precision is not None and recall is not None:
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        structure_acc = self.struct_matches / self.matches if self.matches > 0 else None
        return {"recall": recall, "precision": precision, "f1": f1, "structure_acc": structure_acc}

    def reset(self) -> None:
        self.num_gts = 0
        self.num_preds = 0
        self.matches = 0
        self.struct_matches = 0


class FormulaMetric:
    max_order: int = 4
    counters: tuple[str, ...] = (
        "exact",
        "edit_similarity",
        "total",
        "pred_len",
        "gt_len",
        *(f"ngram_matches_{n}" for n in range(1, max_order + 1)),
        *(f"ngram_totals_{n}" for n in range(1, max_order + 1)),
    )

    def __init__(self) -> None:
        self.reset()

    def update(self, gt: list[str], pred: list[str]) -> None:
        from runeocr.engine.datasets import tokenize_latex

        if len(gt) != len(pred):
            raise AssertionError("prediction size does not match with ground-truth labels size")

        for gt_latex, pred_latex in zip(gt, pred):
            gt_tokens, pred_tokens = tokenize_latex(gt_latex), tokenize_latex(pred_latex)
            self.exact += int(gt_tokens == pred_tokens)
            length = max(len(gt_tokens), len(pred_tokens))
            self.edit_similarity += 1 - Levenshtein.distance(gt_tokens, pred_tokens) / length if length > 0 else 1.0
            self.pred_len += len(pred_tokens)
            self.gt_len += len(gt_tokens)
            for n in range(1, self.max_order + 1):
                gt_ngrams = Counter(tuple(gt_tokens[i : i + n]) for i in range(len(gt_tokens) - n + 1))
                pred_ngrams = Counter(tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1))
                matches = sum((gt_ngrams & pred_ngrams).values())
                setattr(self, f"ngram_matches_{n}", getattr(self, f"ngram_matches_{n}") + matches)
                setattr(
                    self, f"ngram_totals_{n}", getattr(self, f"ngram_totals_{n}") + max(len(pred_tokens) - n + 1, 0)
                )
        self.total += len(gt)

    def summary(self) -> dict[str, float]:
        if self.total == 0:
            raise AssertionError("you need to update the metric before getting the summary")

        precisions = [
            getattr(self, f"ngram_matches_{n}") / getattr(self, f"ngram_totals_{n}")
            if getattr(self, f"ngram_totals_{n}") > 0
            else 0.0
            for n in range(1, self.max_order + 1)
        ]
        if min(precisions) > 0 and self.pred_len > 0:
            brevity_penalty = 1.0 if self.pred_len > self.gt_len else float(np.exp(1 - self.gt_len / self.pred_len))
            bleu = brevity_penalty * float(np.exp(np.mean(np.log(precisions))))
        else:
            bleu = 0.0
        return dict(
            exact_match=self.exact / self.total,
            edit_similarity=self.edit_similarity / self.total,
            bleu=bleu,
        )

    def reset(self) -> None:
        self.exact = 0
        self.edit_similarity = 0.0
        self.total = 0
        self.pred_len = 0
        self.gt_len = 0
        for n in range(1, self.max_order + 1):
            setattr(self, f"ngram_matches_{n}", 0)
            setattr(self, f"ngram_totals_{n}", 0)


class OCRMetric:
    def __init__(
        self,
        iou_thresh: float = 0.5,
        use_polygons: bool = False,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.use_polygons = use_polygons
        self.reset()

    def update(
        self,
        gt_boxes: np.ndarray,
        pred_boxes: np.ndarray,
        gt_labels: list[str],
        pred_labels: list[str],
    ) -> None:
        if self.use_polygons:
            _check_gt_polygons(gt_boxes)
        if gt_boxes.shape[0] != len(gt_labels) or pred_boxes.shape[0] != len(pred_labels):
            raise AssertionError(
                "there should be the same number of boxes and string both for the ground truth and the predictions"
            )

        if gt_boxes.shape[0] > 0 and pred_boxes.shape[0] > 0:
            if self.use_polygons:
                iou_mat = polygon_iou(gt_boxes, pred_boxes)
            else:
                iou_mat = box_iou(gt_boxes, pred_boxes)

            self.tot_iou += float(iou_mat.max(axis=0).sum())

            gt_indices, pred_indices = linear_sum_assignment(-iou_mat)
            is_kept = iou_mat[gt_indices, pred_indices] >= self.iou_thresh
            for gt_idx, pred_idx in zip(gt_indices[is_kept], pred_indices[is_kept]):
                _raw, _caseless, _anyascii, _unicase = string_match(gt_labels[gt_idx], pred_labels[pred_idx])
                self.raw_matches += int(_raw)
                self.caseless_matches += int(_caseless)
                self.anyascii_matches += int(_anyascii)
                self.unicase_matches += int(_unicase)

        self.num_gts += gt_boxes.shape[0]
        self.num_preds += pred_boxes.shape[0]

    def summary(self) -> tuple[dict[str, float | None], dict[str, float | None], float | None]:
        recall = dict(
            raw=self.raw_matches / self.num_gts if self.num_gts > 0 else None,
            caseless=self.caseless_matches / self.num_gts if self.num_gts > 0 else None,
            anyascii=self.anyascii_matches / self.num_gts if self.num_gts > 0 else None,
            unicase=self.unicase_matches / self.num_gts if self.num_gts > 0 else None,
        )

        precision = dict(
            raw=self.raw_matches / self.num_preds if self.num_preds > 0 else None,
            caseless=self.caseless_matches / self.num_preds if self.num_preds > 0 else None,
            anyascii=self.anyascii_matches / self.num_preds if self.num_preds > 0 else None,
            unicase=self.unicase_matches / self.num_preds if self.num_preds > 0 else None,
        )

        mean_iou = round(self.tot_iou / self.num_preds, 2) if self.num_preds > 0 else None

        return recall, precision, mean_iou

    def reset(self) -> None:
        self.num_gts = 0
        self.num_preds = 0
        self.tot_iou = 0.0
        self.raw_matches = 0
        self.caseless_matches = 0
        self.anyascii_matches = 0
        self.unicase_matches = 0


class DetectionMetric:
    def __init__(
        self,
        iou_thresh: float = 0.5,
        use_polygons: bool = False,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.use_polygons = use_polygons
        self.reset()

    def update(
        self,
        gt_boxes: np.ndarray,
        pred_boxes: np.ndarray,
        gt_labels: np.ndarray,
        pred_labels: np.ndarray,
    ) -> None:
        if self.use_polygons:
            _check_gt_polygons(gt_boxes)
        if gt_boxes.shape[0] != gt_labels.shape[0] or pred_boxes.shape[0] != pred_labels.shape[0]:
            raise AssertionError(
                "there should be the same number of boxes and string both for the ground truth and the predictions"
            )

        if gt_boxes.shape[0] > 0 and pred_boxes.shape[0] > 0:
            if self.use_polygons:
                iou_mat = polygon_iou(gt_boxes, pred_boxes)
            else:
                iou_mat = box_iou(gt_boxes, pred_boxes)

            self.tot_iou += float(iou_mat.max(axis=0).sum())

            gt_indices, pred_indices = linear_sum_assignment(-iou_mat)
            is_kept = iou_mat[gt_indices, pred_indices] >= self.iou_thresh
            self.num_matches += int((gt_labels[gt_indices[is_kept]] == pred_labels[pred_indices[is_kept]]).sum())

        self.num_gts += gt_boxes.shape[0]
        self.num_preds += pred_boxes.shape[0]

    def summary(self) -> tuple[float | None, float | None, float | None]:
        recall = self.num_matches / self.num_gts if self.num_gts > 0 else None

        precision = self.num_matches / self.num_preds if self.num_preds > 0 else None

        mean_iou = round(self.tot_iou / self.num_preds, 2) if self.num_preds > 0 else None

        return recall, precision, mean_iou

    def reset(self) -> None:
        self.num_gts = 0
        self.num_preds = 0
        self.tot_iou = 0.0
        self.num_matches = 0


class ObjectDetectionMetric:
    # Implements a COCO-style object detection metric (mAP@[.5:.95]) inspired by the COCO evaluation protocol.

    def __init__(
        self,
        iou_thresholds: np.ndarray | None = None,
        num_classes: int | None = None,
        use_polygons: bool = False,
    ) -> None:
        self.iou_thresholds = iou_thresholds if iou_thresholds is not None else np.round(np.arange(0.5, 1.0, 0.05), 2)
        self.num_classes = num_classes
        self.use_polygons = use_polygons
        self.reset()

    def update(
        self,
        gt_boxes: np.ndarray,
        pred_boxes: np.ndarray,
        gt_labels: np.ndarray,
        pred_labels: np.ndarray,
        pred_scores: np.ndarray,
    ) -> None:
        if self.use_polygons:
            _check_gt_polygons(gt_boxes)
        if (
            gt_boxes.shape[0] != gt_labels.shape[0]
            or pred_boxes.shape[0] != pred_labels.shape[0]
            or pred_boxes.shape[0] != pred_scores.shape[0]
        ):
            raise AssertionError("Mismatch between boxes, labels, scores")

        self._gts.append({"boxes": gt_boxes, "labels": gt_labels})
        self._preds.append({"boxes": pred_boxes, "labels": pred_labels, "scores": pred_scores})

    def summary(self) -> dict[str, float | dict[float, float]]:
        if len(self._gts) == 0:
            raise AssertionError("No samples added")

        if self.num_classes is None:
            labels = []
            for g in self._gts:
                labels.extend(g["labels"].tolist())
            for p in self._preds:
                labels.extend(p["labels"].tolist())
            classes = np.unique(labels)
        else:
            classes = np.arange(self.num_classes)

        ap_per_iou = {}

        for iou_thresh in self.iou_thresholds:
            class_aps = []

            for c in classes:
                gt_by_image = {}
                total_gt = 0

                for img_idx, gt in enumerate(self._gts):
                    mask = gt["labels"] == c
                    gt_boxes = gt["boxes"][mask]

                    gt_by_image[img_idx] = {
                        "boxes": gt_boxes,
                        "matched": np.zeros(len(gt_boxes), dtype=bool),
                    }

                    total_gt += len(gt_boxes)

                if total_gt == 0:
                    continue

                detections = []

                for img_idx, pred in enumerate(self._preds):
                    mask = pred["labels"] == c

                    pred_boxes = pred["boxes"][mask]
                    pred_scores = pred["scores"][mask]

                    for box, score in zip(pred_boxes, pred_scores):
                        detections.append({
                            "image_id": img_idx,
                            "box": box,
                            "score": float(score),
                        })

                if len(detections) == 0:
                    class_aps.append(0.0)
                    continue

                detections.sort(key=lambda x: -x["score"])

                tp = np.zeros(len(detections))
                fp = np.zeros(len(detections))

                for det_idx, det in enumerate(detections):
                    img_idx = det["image_id"]
                    pred_box = det["box"]

                    gt_data = gt_by_image[img_idx]
                    gt_boxes = gt_data["boxes"]

                    if len(gt_boxes) == 0:
                        fp[det_idx] = 1
                        continue

                    if self.use_polygons:
                        iou_mat = polygon_iou(
                            gt_boxes,
                            np.expand_dims(pred_box, axis=0),
                        )
                    else:
                        iou_mat = box_iou(
                            gt_boxes,
                            np.expand_dims(pred_box, axis=0),
                        )

                    ious = np.where(gt_data["matched"], -1.0, iou_mat[:, 0])

                    best_gt = np.argmax(ious)
                    best_iou = ious[best_gt]

                    if best_iou >= iou_thresh:
                        tp[det_idx] = 1
                        gt_data["matched"][best_gt] = True
                    else:
                        fp[det_idx] = 1

                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)

                recall = tp_cum / total_gt
                precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

                ap = self._compute_ap(recall, precision)
                class_aps.append(ap)

            ap_per_iou[float(iou_thresh)] = float(np.mean(class_aps)) if len(class_aps) > 0 else 0.0

        map_value = float(np.mean(list(ap_per_iou.values())))
        ap50 = next((ap for thresh, ap in ap_per_iou.items() if np.isclose(thresh, 0.5)), 0.0)
        ap75 = next((ap for thresh, ap in ap_per_iou.items() if np.isclose(thresh, 0.75)), 0.0)

        return {
            "mAP@[.5:.95]": map_value,
            "AP@[.5]": ap50,
            "AP@[.75]": ap75,
            "AP_per_IoU": ap_per_iou,
        }

    def _compute_ap(self, recall: np.ndarray, precision: np.ndarray) -> float:
        precision = np.maximum.accumulate(precision[::-1])[::-1]

        recall_levels = np.linspace(0, 1, 101)
        precisions = np.zeros_like(recall_levels)

        for i, r in enumerate(recall_levels):
            p = precision[recall >= r]
            precisions[i] = np.max(p) if p.size > 0 else 0.0

        return float(np.mean(precisions))

    def reset(self):
        self._gts = []
        self._preds = []
