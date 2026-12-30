import math
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from runeocr.engine.models.classification import vit_det_m, vit_det_s

from ...utils import _bf16_to_float32, load_pretrained_params
from .base import _LWDETR, LWDETRPostProcessor
from .layers import (
    LWDETRDecoder,
    LWDETRHead,
    MultiScaleProjector,
    refine_obb_boxes,
)

__all__ = ["LWDETR", "lw_detr_s", "lw_detr_m"]


default_cfgs: dict[str, dict[str, Any]] = {
    "lw_detr_s": {
        "input_shape": (3, 1024, 1024),
        "mean": (0.798, 0.785, 0.772),
        "std": (0.264, 0.2749, 0.287),
        "class_names": [
            "Caption",
            "Footnote",
            "Formula",
            "List-item",
            "Page-footer",
            "Page-header",
            "Picture",
            "Section-header",
            "Table",
            "Text",
            "Title",
        ],
        "url": "lw_detr_s-ebbd6ab9.pt",
    },
    "lw_detr_m": {
        "input_shape": (3, 1024, 1024),
        "mean": (0.798, 0.785, 0.772),
        "std": (0.264, 0.2749, 0.287),
        "class_names": [
            "Caption",
            "Footnote",
            "Formula",
            "List-item",
            "Page-footer",
            "Page-header",
            "Picture",
            "Section-header",
            "Table",
            "Text",
            "Title",
        ],
        "url": "lw_detr_m-12c799e1.pt",
    },
}


def _obb_covariance_components(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = boxes[..., 2].clamp(min=1e-6)
    h = boxes[..., 3].clamp(min=1e-6)
    rot = F.normalize(boxes[..., 4:6], dim=-1, eps=1e-6)
    sin, cos = rot[..., 0], rot[..., 1]

    var_w = w.pow(2) / 12.0
    var_h = h.pow(2) / 12.0
    cos2 = cos.pow(2)
    sin2 = sin.pow(2)

    a = var_w * cos2 + var_h * sin2
    b = var_w * sin2 + var_h * cos2
    c = (var_w - var_h) * cos * sin
    return a, b, c


def _probiou(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    pairwise: bool = False,
    scale: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    boxes1 = boxes1.float()
    boxes2 = boxes2.float()

    if scale != 1.0:
        boxes1 = torch.cat([boxes1[..., :4] * scale, boxes1[..., 4:]], dim=-1)
        boxes2 = torch.cat([boxes2[..., :4] * scale, boxes2[..., 4:]], dim=-1)

    x1, y1 = boxes1[..., 0], boxes1[..., 1]
    x2, y2 = boxes2[..., 0], boxes2[..., 1]
    a1, b1, c1 = _obb_covariance_components(boxes1)
    a2, b2, c2 = _obb_covariance_components(boxes2)

    if pairwise:
        x1, y1, a1, b1, c1 = (t.unsqueeze(-1) for t in (x1, y1, a1, b1, c1))
        x2, y2, a2, b2, c2 = (t.unsqueeze(-2) for t in (x2, y2, a2, b2, c2))

    denom = (a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps
    t1 = ((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2)) / denom * 0.25
    t2 = ((c1 + c2) * (x2 - x1) * (y1 - y2)) / denom * 0.5
    t3 = (
        ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2)).clamp(min=eps)
        / (4 * ((a1 * b1 - c1.pow(2)).clamp(min=eps) * (a2 * b2 - c2.pow(2)).clamp(min=eps)).sqrt() + eps)
        + eps
    ).log() * 0.5

    bhattacharyya = (t1 + t2 + t3).clamp(min=eps, max=100.0)
    hellinger = (1.0 - (-bhattacharyya).exp() + eps).sqrt()
    return 1.0 - hellinger


class LWDETRBackbone(nn.Module):
    def __init__(
        self,
        encoder_fn: nn.Module,
        out_channels: int = 256,
        num_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.encoder = encoder_fn

        _is_training = self.encoder.training

        self.encoder.eval()
        with torch.no_grad():
            in_shape = (3, 512, 512)
            out = self.encoder(torch.zeros((1, *in_shape)))
            _shapes = [feat.shape[1] for feat in out]
        self.encoder.train(_is_training)

        self.projector = MultiScaleProjector(
            in_channels=_shapes,
            out_channels=out_channels,
            num_blocks=num_blocks,
        )

    def _resize_valid_mask(self, mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if mask.dtype != torch.bool:
            mask = mask.bool()

        valid = mask.float().unsqueeze(1)

        if self.training:  # pragma: no cover
            if (valid.flatten(1).sum(dim=1) == 0).any():
                bad = torch.where(valid.flatten(1).sum(dim=1) == 0)[0].tolist()
                raise RuntimeError(f"Input masks are fully padded before resizing: {bad}")

        h_in, w_in = int(mask.shape[-2]), int(mask.shape[-1])
        h_out, w_out = int(size[0]), int(size[1])
        kh, kw = h_in // h_out, w_in // w_out
        resized_mask = (F.max_pool2d(valid, kernel_size=(kh, kw), stride=(kh, kw)) > 0).squeeze(1)

        if self.training:  # pragma: no cover
            if (~resized_mask).flatten(1).all(dim=1).any():
                bad = torch.where((~resized_mask).flatten(1).all(dim=1))[0].tolist()
                raise RuntimeError(f"Feature masks became fully padded after resizing: {bad}")

        return resized_mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        feats = self.encoder(x)
        feats = self.projector(feats)
        if mask is None:  # pragma: no cover
            mask = torch.ones((x.shape[0], x.shape[2], x.shape[3]), dtype=torch.bool, device=x.device)
        return [(feat, self._resize_valid_mask(mask, feat.shape[2:])) for feat in feats]


class LWDETR(nn.Module, _LWDETR):
    def __init__(
        self,
        feat_extractor: LWDETRBackbone,
        class_names: list[str],
        score_thresh: float = 0.5,
        iou_thresh: float = 0.5,
        d_model: int = 256,
        num_queries: int = 195,
        group_detr: int = 13,
        dec_layers: int = 3,
        sa_num_heads: int = 8,
        ca_num_heads: int = 16,
        ff_dim: int = 2048,
        dec_n_points: int = 2,
        dropout_prob: float = 0.0,
        assume_straight_pages: bool = True,
        exportable: bool = False,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.class_names: list[str] = class_names
        self.num_classes = len(self.class_names)
        self.cfg = cfg
        self.exportable = exportable
        self.assume_straight_pages = assume_straight_pages

        self.feat_extractor = feat_extractor

        self.group_detr = group_detr
        self.num_queries = num_queries
        self.d_model = d_model

        self.reference_point_embed = nn.Embedding(self.num_queries * self.group_detr, 6)

        self.query_feat = nn.Embedding(self.num_queries * self.group_detr, self.d_model)

        self.class_embed = nn.Linear(self.d_model, self.num_classes)
        self.bbox_embed = LWDETRHead(self.d_model, self.d_model, 6, num_layers=3)

        self.decoder = LWDETRDecoder(
            num_layers=dec_layers,
            d_model=d_model,
            sa_num_heads=sa_num_heads,
            ca_num_heads=ca_num_heads,
            ff_dim=ff_dim,
            dec_n_points=dec_n_points,
            group_detr=group_detr,
            dropout_prob=dropout_prob,
            bbox_embed=self.bbox_embed,
        )

        self.enc_output = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(self.group_detr)])
        self.enc_output_norm = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.group_detr)])

        self.enc_out_bbox_embed = nn.ModuleList([
            LWDETRHead(self.d_model, self.d_model, 6, num_layers=3) for _ in range(self.group_detr)
        ])
        self.enc_out_class_embed = nn.ModuleList([
            nn.Linear(self.d_model, self.num_classes) for _ in range(self.group_detr)
        ])

        self.postprocessor = LWDETRPostProcessor(
            num_classes=self.num_classes,
            score_thresh=score_thresh,
            iou_thresh=iou_thresh,
            assume_straight_pages=self.assume_straight_pages,
        )

        for n, m in self.named_modules():
            if n.startswith("feat_extractor."):
                continue

            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

            if isinstance(m, nn.Linear) and m.out_features == self.num_classes:
                prior_prob = 0.01
                bias_value = -math.log((1 - prior_prob) / prior_prob)
                if m.bias is not None:
                    nn.init.constant_(m.bias, bias_value)

        with torch.no_grad():
            for head in [self.bbox_embed, *self.enc_out_bbox_embed]:
                last = head.layers[-1]
                last.weight.zero_()
                last.bias.zero_()
                last.bias[5] = 1.0

            self.reference_point_embed.weight.zero_()
            self.reference_point_embed.weight[:, 5] = 1.0

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        load_pretrained_params(self, path_or_url, **kwargs)

    def gen_encoder_output_proposals(
        self, enc_output: torch.Tensor, valid_mask: torch.Tensor, spatial_shapes: list[tuple[int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = enc_output.shape[0]
        proposals = []
        _cur = 0

        for level, (height, width) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(height, dtype=enc_output.dtype, device=enc_output.device),
                torch.arange(width, dtype=enc_output.dtype, device=enc_output.device),
                indexing="ij",
            )

            grid = torch.stack([grid_x, grid_y], dim=-1)
            grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)

            scale = torch.tensor(
                [width, height],
                dtype=enc_output.dtype,
                device=enc_output.device,
            ).view(1, 1, 1, 2)

            grid = (grid + 0.5) / scale
            width_height = torch.ones_like(grid) * 0.05 * (2.0**level)
            sin = torch.zeros_like(grid[..., :1])
            cos = torch.ones_like(grid[..., :1])
            proposal = torch.cat((grid, width_height, sin, cos), dim=-1).view(batch_size, -1, 6)
            proposals.append(proposal)
            _cur += height * width

        output_proposals = torch.cat(proposals, dim=1)

        spatial_valid = ((output_proposals[..., :4] > 0.01) & (output_proposals[..., :4] < 0.99)).all(
            dim=-1, keepdim=True
        )
        invalid_mask = ~valid_mask.unsqueeze(-1) | ~spatial_valid

        output_proposals = output_proposals.masked_fill(invalid_mask, 0.0)
        object_query = enc_output.masked_fill(invalid_mask, 0.0)

        return object_query, output_proposals, invalid_mask

    def forward(
        self,
        input: torch.Tensor,
        masks: torch.Tensor | None = None,
        target: list[dict[str, np.ndarray]] | None = None,
        return_model_output: bool = False,
        return_preds: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        feats = self.feat_extractor(input, masks)

        sources: list[torch.Tensor] = []
        feats_masks: list[torch.Tensor] = []

        for source, mask in feats:
            sources.append(source)
            feats_masks.append(mask)
            if mask is None:  # pragma: no cover
                raise ValueError("No attention mask was provided")

        if self.training:
            reference_points = self.reference_point_embed.weight
            query_feat = self.query_feat.weight
        else:
            reference_points = self.reference_point_embed.weight[: self.num_queries]
            query_feat = self.query_feat.weight[: self.num_queries]

        source_flatten_list: list[torch.Tensor] = []
        mask_flatten_list: list[torch.Tensor] = []
        spatial_shapes_list: list[tuple[int, int]] = []
        for source, mask in zip(sources, feats_masks):
            batch_size, num_channels, height, width = source.shape
            spatial_shape = (height, width)
            spatial_shapes_list.append(spatial_shape)
            source = source.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            source_flatten_list.append(source)
            mask_flatten_list.append(mask)
        source_flatten = torch.cat(source_flatten_list, 1)
        mask_flatten = torch.cat(mask_flatten_list, 1)

        tgt = query_feat.unsqueeze(0).expand(batch_size, -1, -1)
        reference_points = reference_points.unsqueeze(0).expand(batch_size, -1, -1)

        object_query_embedding, output_proposals, invalid_mask = self.gen_encoder_output_proposals(
            source_flatten, mask_flatten, spatial_shapes_list
        )

        group_detr = self.group_detr if self.training else 1
        topk = self.num_queries

        topk_coords_logits_list: list[torch.Tensor] = []

        all_group_enc_logits: list[torch.Tensor] = []
        all_group_enc_coords: list[torch.Tensor] = []

        for group_id in range(group_detr):
            group_object_query = self.enc_output[group_id](object_query_embedding)
            group_object_query = self.enc_output_norm[group_id](group_object_query)

            group_enc_outputs_class = self.enc_out_class_embed[group_id](group_object_query)

            group_enc_outputs_class_masked = group_enc_outputs_class.masked_fill(invalid_mask, float("-inf"))

            group_delta_bbox = self.enc_out_bbox_embed[group_id](group_object_query)
            group_enc_outputs_coord = refine_obb_boxes(output_proposals, group_delta_bbox)

            group_topk_proposals = torch.topk(group_enc_outputs_class_masked.max(-1)[0], topk, dim=1)[1]

            group_topk_coords_logits_undetach = torch.gather(
                group_enc_outputs_coord,
                1,
                group_topk_proposals.unsqueeze(-1).repeat(1, 1, 6),
            )
            group_topk_logits_undetach = torch.gather(
                group_enc_outputs_class,
                1,
                group_topk_proposals.unsqueeze(-1).repeat(1, 1, self.num_classes),
            )
            all_group_enc_logits.append(group_topk_logits_undetach)
            all_group_enc_coords.append(group_topk_coords_logits_undetach)

            topk_coords_logits_list.append(group_topk_coords_logits_undetach.detach())

        topk_coords_logits = torch.cat(topk_coords_logits_list, 1)
        reference_points = refine_obb_boxes(topk_coords_logits, reference_points)

        last_hidden_states, intermediate, intermediate_reference_points = self.decoder(
            inputs_embeds=tgt,
            reference_points=reference_points,
            spatial_shapes_list=spatial_shapes_list,
            encoder_hidden_states=source_flatten,
            encoder_attention_mask=mask_flatten,
        )

        logits = self.class_embed(last_hidden_states)
        pred_boxes_delta = self.bbox_embed(last_hidden_states)
        pred_boxes = refine_obb_boxes(intermediate_reference_points[-1], pred_boxes_delta)

        out: dict[str, Any] = {}

        logits = _bf16_to_float32(logits)
        pred_boxes = _bf16_to_float32(pred_boxes)

        if self.exportable:
            out["logits"] = logits
            out["pred_boxes"] = pred_boxes
            return out

        if return_model_output or target is None or return_preds:
            out["logits"] = logits

        if target is None or return_preds:
            @torch.compiler.disable
            def _postprocess(logits, boxes):
                return self.postprocessor(logits, boxes)

            out["preds"] = _postprocess(logits.detach().cpu().numpy(), pred_boxes.detach().cpu().numpy())

        if target is not None:
            processed_targets = self.build_target(target, self.class_names)

            box_scale = float(max(input.shape[-2], input.shape[-1]))

            logits_sets = list(logits.chunk(group_detr, dim=1))
            boxes_sets = list(pred_boxes.chunk(group_detr, dim=1))
            for i in range(intermediate.shape[0] - 1):
                aux_logits = self.class_embed(intermediate[i])
                aux_boxes_delta = self.bbox_embed(intermediate[i])
                aux_boxes = refine_obb_boxes(intermediate_reference_points[i], aux_boxes_delta)
                logits_sets.extend(aux_logits.chunk(group_detr, dim=1))
                boxes_sets.extend(aux_boxes.chunk(group_detr, dim=1))
            logits_sets.extend(all_group_enc_logits)
            boxes_sets.extend(all_group_enc_coords)

            out["loss"] = self._compute_sets_loss(
                torch.stack([t.float() for t in logits_sets]),
                torch.stack([t.float() for t in boxes_sets]),
                processed_targets,
                box_scale=box_scale,
                set_weight=1.0 / group_detr,
            )

        return out

    def compute_loss(
        self,
        logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: list[dict[str, np.ndarray]],
        cls_loss_weight: float = 1.0,
        l1_loss_weight: float = 5.0,
        iou_loss_weight: float = 2.0,
        box_scale: float = 1024.0,
    ) -> torch.Tensor:
        return self._compute_sets_loss(
            logits.float().unsqueeze(0),
            pred_boxes.float().unsqueeze(0),
            targets,
            cls_loss_weight=cls_loss_weight,
            l1_loss_weight=l1_loss_weight,
            iou_loss_weight=iou_loss_weight,
            box_scale=box_scale,
        )

    @staticmethod
    def _pad_targets(
        targets: list[dict[str, np.ndarray]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        counts = [int(np.asarray(sample["labels"]).size) for sample in targets]
        n_max = max(max(counts), 1)
        boxes = np.zeros((len(targets), n_max, 6), dtype=np.float32)
        labels = np.zeros((len(targets), n_max), dtype=np.int64)
        for b, (sample, n) in enumerate(zip(targets, counts)):
            if n:
                boxes[b, :n] = np.asarray(sample["boxes"], dtype=np.float32).reshape(-1, 6)
                labels[b, :n] = np.asarray(sample["labels"], dtype=np.int64).reshape(-1)
        packed = torch.from_numpy(np.concatenate([boxes.reshape(len(targets), -1), labels.astype(np.float32)], 1))
        packed = packed.to(device)
        boxes_t = packed[:, : n_max * 6].reshape(len(targets), n_max, 6)
        labels_t = packed[:, n_max * 6 :].long()
        return boxes_t, labels_t, counts

    def _compute_sets_loss(
        self,
        logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: list[dict[str, np.ndarray]],
        cls_loss_weight: float = 1.0,
        l1_loss_weight: float = 5.0,
        iou_loss_weight: float = 2.0,
        box_scale: float = 1024.0,
        set_weight: float = 1.0,
    ) -> torch.Tensor:
        alpha, gamma, eps = 0.25, 2.0, 1e-8
        device = logits.device
        n_sets, batch_size, _num_queries, _num_classes = logits.shape

        tgt_boxes, tgt_labels, counts = self._pad_targets(targets, device)
        num_boxes = max(sum(counts), 1)

        prob = logits.sigmoid()

        with torch.no_grad():
            neg_cost = (1 - alpha) * prob.pow(gamma) * (-(1 - prob + eps).log())
            pos_cost = alpha * (1 - prob).pow(gamma) * (-(prob + eps).log())
            label_idx = tgt_labels[None, :, None, :].expand(n_sets, -1, prob.shape[2], -1)
            cost_class = pos_cost.gather(-1, label_idx) - neg_cost.gather(-1, label_idx)

            cost_bbox = torch.cdist(
                pred_boxes[..., :4].reshape(n_sets * batch_size, -1, 4),
                tgt_boxes[None, :, :, :4].expand(n_sets, -1, -1, -1).reshape(n_sets * batch_size, -1, 4),
                p=1,
            ).reshape(n_sets, batch_size, -1, tgt_boxes.shape[1])

            cost_iou = -_probiou(
                pred_boxes, tgt_boxes.unsqueeze(0).expand(n_sets, -1, -1, -1), pairwise=True, scale=box_scale
            )

            cost = (2.0 * cost_class + 5.0 * cost_bbox + 2.0 * cost_iou).cpu().numpy()

        matched_set_ids: list[np.ndarray] = []
        matched_sample_ids: list[np.ndarray] = []
        matched_query_ids: list[np.ndarray] = []
        matched_target_ids: list[np.ndarray] = []
        for sample_id, num_targets in enumerate(counts):
            if num_targets == 0:
                continue
            for set_id in range(n_sets):
                query_ids, target_ids = linear_sum_assignment(cost[set_id, sample_id, :, :num_targets])
                matched_set_ids.append(np.full_like(query_ids, set_id))
                matched_sample_ids.append(np.full_like(query_ids, sample_id))
                matched_query_ids.append(query_ids)
                matched_target_ids.append(target_ids)
        if matched_set_ids:
            matched = torch.from_numpy(
                np.stack([
                    np.concatenate(ids)
                    for ids in (matched_set_ids, matched_sample_ids, matched_query_ids, matched_target_ids)
                ])
            ).to(device, dtype=torch.long)
            set_ids, sample_ids, query_ids_t, target_ids_t = matched
        else:
            set_ids = sample_ids = query_ids_t = target_ids_t = torch.empty(0, dtype=torch.long, device=device)

        matched_pred_boxes = pred_boxes[set_ids, sample_ids, query_ids_t]
        matched_tgt_boxes = tgt_boxes[sample_ids, target_ids_t]
        matched_tgt_labels = tgt_labels[sample_ids, target_ids_t]

        pos_weights = torch.zeros_like(logits)
        neg_weights = prob.pow(gamma)
        if len(set_ids) > 0:
            with torch.no_grad():
                ious = _probiou(matched_pred_boxes, matched_tgt_boxes, scale=box_scale).clamp(min=0.0, max=1.0)
                t = prob[set_ids, sample_ids, query_ids_t, matched_tgt_labels].pow(alpha) * ious.pow(1 - alpha)
                t = t.clamp(min=0.01)
            pos_weights[set_ids, sample_ids, query_ids_t, matched_tgt_labels] = t
            neg_weights[set_ids, sample_ids, query_ids_t, matched_tgt_labels] = 1 - t

        cls_loss = -(pos_weights * (prob + eps).log() + neg_weights * (1 - prob + eps).log())
        loss = cls_loss_weight * cls_loss.sum() / num_boxes

        if len(set_ids) > 0:
            l1_loss = F.l1_loss(matched_pred_boxes[:, :4], matched_tgt_boxes[:, :4], reduction="sum") / num_boxes
            probiou_loss = (1 - _probiou(matched_pred_boxes, matched_tgt_boxes, scale=box_scale)).sum() / num_boxes
            loss = loss + l1_loss_weight * l1_loss + iou_loss_weight * probiou_loss

        return loss * set_weight


def _lw_detr(
    arch: str,
    pretrained: bool,
    backbone_fn: Callable[[bool], nn.Module],
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> LWDETR:
    kwargs["class_names"] = kwargs.get("class_names", default_cfgs[arch].get("class_names", []))

    _cfg = deepcopy(default_cfgs[arch])
    _cfg["class_names"] = sorted(kwargs["class_names"])
    kwargs.pop("class_names")

    backbone = backbone_fn(  # type: ignore[call-arg]
        False,
        include_top=False,
        input_shape=default_cfgs[arch]["input_shape"],
        patch_size=kwargs.pop("patch_size", (16, 16)),
    )
    feat_extractor = LWDETRBackbone(encoder_fn=backbone)

    model = LWDETR(
        feat_extractor,
        cfg=_cfg,
        class_names=_cfg["class_names"],
        **kwargs,
    )
    if pretrained:
        _ignore_keys = ignore_keys if _cfg["class_names"] != sorted(default_cfgs[arch].get("class_names", [])) else None
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=_ignore_keys)

    return model


def lw_detr_s(pretrained: bool = False, **kwargs: Any) -> LWDETR:
    return _lw_detr(
        "lw_detr_s",
        pretrained,
        vit_det_s,
        ignore_keys=[
            "class_embed.weight",
            "class_embed.bias",
            *[f"enc_out_class_embed.{i}.weight" for i in range(kwargs.get("group_detr", 13))],
            *[f"enc_out_class_embed.{i}.bias" for i in range(kwargs.get("group_detr", 13))],
        ],
        **kwargs,
    )


def lw_detr_m(pretrained: bool = False, **kwargs: Any) -> LWDETR:
    return _lw_detr(
        "lw_detr_m",
        pretrained,
        vit_det_m,
        ignore_keys=[
            "class_embed.weight",
            "class_embed.bias",
            *[f"enc_out_class_embed.{i}.weight" for i in range(kwargs.get("group_detr", 13))],
            *[f"enc_out_class_embed.{i}.bias" for i in range(kwargs.get("group_detr", 13))],
        ],
        **kwargs,
    )
