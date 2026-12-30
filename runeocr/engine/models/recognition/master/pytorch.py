from collections.abc import Callable
from copy import deepcopy
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models._utils import IntermediateLayerGetter

from runeocr.engine.datasets import VOCABS
from runeocr.engine.models.classification import magc_resnet31
from runeocr.engine.models.modules.transformer import Decoder, MultiHeadAttention, PositionalEncoding

from ..._utils import ConfidenceAggregation, aggregate_confidence
from ...utils import _bf16_to_float32, load_pretrained_params
from .base import _MASTER, _MASTERPostProcessor

__all__ = ["MASTER", "master"]


default_cfgs: dict[str, dict[str, Any]] = {
    "master": {
        "mean": (0.694, 0.695, 0.693),
        "std": (0.299, 0.296, 0.301),
        "input_shape": (3, 32, 128),
        "vocab": VOCABS["french"],
        "url": "master-fde31e4a.pt",
    },
}


class MASTER(_MASTER, nn.Module):
    def __init__(
        self,
        feature_extractor: nn.Module,
        vocab: str,
        d_model: int = 512,
        dff: int = 2048,
        num_heads: int = 8,
        num_layers: int = 3,
        max_length: int = 50,
        dropout: float = 0.2,
        input_shape: tuple[int, int, int] = (3, 32, 128),
        exportable: bool = False,
        cfg: dict[str, Any] | None = None,
        confidence_aggregation: ConfidenceAggregation = "min",
    ) -> None:
        super().__init__()

        self.exportable = exportable
        self.max_length = max_length
        self.d_model = d_model
        self.vocab = vocab
        self.cfg = cfg
        self.vocab_size = len(vocab)

        self.feat_extractor = feature_extractor
        self.positional_encoding = PositionalEncoding(self.d_model, dropout, max_len=input_shape[1] * input_shape[2])

        self.decoder = Decoder(
            num_layers=num_layers,
            d_model=self.d_model,
            num_heads=num_heads,
            vocab_size=self.vocab_size + 3,
            dff=dff,
            dropout=dropout,
            maximum_position_encoding=self.max_length,
        )

        self.linear = nn.Linear(self.d_model, self.vocab_size + 3)
        self.postprocessor = MASTERPostProcessor(vocab=self.vocab, confidence_aggregation=confidence_aggregation)

        for n, m in self.named_modules():
            if n.startswith("feat_extractor."):
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_source_and_target_mask(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # borrowed and slightly modified from  https://github.com/wenwenyu/MASTER-pytorch
        # NOTE: nn.TransformerDecoder takes the inverse from this implementation
        # [True, True, True, ..., False, False, False] -> False is masked
        # (N, 1, 1, max_length)
        target_pad_mask = (target != self.vocab_size + 2).unsqueeze(1).unsqueeze(1)
        target_length = target.size(1)
        target_sub_mask = torch.tril(torch.ones((target_length, target_length), device=source.device), diagonal=0).to(
            dtype=torch.bool
        )
        source_mask = torch.ones((target_length, source.size(1)), dtype=torch.uint8, device=source.device)
        target_mask = target_pad_mask & target_sub_mask
        return source_mask, target_mask.int()

    @staticmethod
    def compute_loss(
        model_output: torch.Tensor,
        gt: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> torch.Tensor:
        input_len = model_output.shape[1]
        seq_len = seq_len + 1
        cce = F.cross_entropy(model_output[:, :-1, :].permute(0, 2, 1), gt[:, 1:], reduction="none")
        mask_2d = torch.arange(input_len - 1, device=model_output.device)[None, :] >= seq_len[:, None]
        cce[mask_2d] = 0

        ce_loss = cce.sum(1) / seq_len.to(dtype=model_output.dtype)
        return ce_loss.mean()

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        load_pretrained_params(self, path_or_url, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        target: list[str] | None = None,
        return_model_output: bool = False,
        return_preds: bool = False,
    ) -> dict[str, Any]:
        features = self.feat_extractor(x)["features"]
        b, c, h, w = features.shape
        features = features.view(b, c, h * w).permute((0, 2, 1))
        encoded = self.positional_encoding(features)

        out: dict[str, Any] = {}

        if self.training and target is None:
            raise ValueError("Need to provide labels during training")

        if target is not None:
            _gt, _seq_len = self.build_target(target)
            gt, seq_len = torch.from_numpy(_gt).to(dtype=torch.long), torch.tensor(_seq_len)
            gt, seq_len = gt.to(x.device), seq_len.to(x.device)

            source_mask, target_mask = self.make_source_and_target_mask(encoded, gt)
            output = self.decoder(gt, encoded, source_mask, target_mask)
            logits = self.linear(output)
        else:
            logits = self.decode(encoded)

        logits = _bf16_to_float32(logits)

        if self.exportable:
            out["logits"] = logits
            return out

        if target is not None:
            out["loss"] = self.compute_loss(logits, gt, seq_len)

        if return_model_output:
            out["out_map"] = logits

        if return_preds:
            @torch.compiler.disable
            def _postprocess(logits: torch.Tensor) -> list[tuple[str, float]]:
                return self.postprocessor(logits)

            out["preds"] = _postprocess(logits)

        return out

    def decode(self, encoded: torch.Tensor) -> torch.Tensor:
        b = encoded.size(0)

        ys = torch.full((b, self.max_length), self.vocab_size + 2, dtype=torch.long, device=encoded.device)
        ys[:, 0] = self.vocab_size + 1

        if torch.compiler.is_exporting():
            return self._decode_loop(encoded, ys)

        cache: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        logits = []
        for i in range(self.max_length):
            step_logits = self.linear(self.decoder(ys[:, i : i + 1], encoded, cache=cache))
            logits.append(step_logits)
            if i + 1 < self.max_length:
                ys[:, i + 1] = step_logits[:, 0].argmax(-1)
                if not self.exportable and (ys == self.vocab_size).any(dim=-1).all():
                    break

        out = torch.cat(logits, dim=1)
        return F.pad(out, (0, 0, 0, self.max_length - out.size(1)))

    def _decode_loop(self, encoded: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        from torch._higher_order_ops.while_loop import while_loop

        decoder = self.decoder
        attentions = [cast(MultiHeadAttention, attention) for attention in decoder.attention]
        source_kv = []
        for attention in decoder.source_attention:
            key, value = cast(MultiHeadAttention, attention).project_kv(encoded, encoded)
            source_kv.append((key.transpose(-2, -1).contiguous(), value))
        num_layers, heads, head_dim = len(attentions), attentions[0].num_heads, attentions[0].d_k
        length, eos = self.max_length, self.vocab_size
        positions = torch.arange(length, device=encoded.device).view(1, -1)

        def cond_fn(step: torch.Tensor, ys: torch.Tensor, logits: torch.Tensor, *buffers: torch.Tensor):
            return (step < length) & ~(ys == eos).any(dim=-1).all()

        def body_fn(step: torch.Tensor, ys: torch.Tensor, logits: torch.Tensor, *buffers: torch.Tensor):
            output, keys, values = decoder.decode_step(
                ys.index_select(1, step.view(1)), step, source_kv, buffers[:num_layers], buffers[num_layers:]
            )
            step_logits = self.linear(output)
            ys = torch.where(positions == step + 1, step_logits[:, 0].argmax(-1, keepdim=True), ys)
            return step + 1, ys, logits.index_copy(1, step.view(1), step_logits), *keys, *values

        buffers = [encoded.new_zeros(encoded.size(0), heads, head_dim, length) for _ in range(num_layers)]
        buffers += [encoded.new_zeros(encoded.size(0), heads, length, head_dim) for _ in range(num_layers)]
        logits = encoded.new_zeros(encoded.size(0), length, self.linear.out_features)
        step = torch.zeros((), dtype=torch.long, device=encoded.device)
        return while_loop(cond_fn, body_fn, (step, ys, logits, *buffers))[2]


class MASTERPostProcessor(_MASTERPostProcessor):
    def __call__(
        self,
        logits: torch.Tensor,
    ) -> list[tuple[str, float]]:
        out_idxs = logits.argmax(-1).detach().cpu().numpy()
        preds_prob = torch.softmax(logits, -1).max(dim=-1)[0].detach().cpu().numpy()

        word_values = [
            "".join(self._embedding[idx] for idx in encoded_seq).split("<eos>")[0] for encoded_seq in out_idxs
        ]
        is_eos = out_idxs == len(self.vocab)
        seq_lens = np.where(is_eos.any(axis=-1), is_eos.argmax(axis=-1), out_idxs.shape[-1])
        probs = [
            aggregate_confidence(preds_prob[i, :seq_len], self.confidence_aggregation)
            for i, seq_len in enumerate(seq_lens)
        ]

        return list(zip(word_values, probs))


def _master(
    arch: str,
    pretrained: bool,
    backbone_fn: Callable[[bool], nn.Module],
    layer: str,
    pretrained_backbone: bool = True,
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> MASTER:
    pretrained_backbone = pretrained_backbone and not pretrained

    _cfg = deepcopy(default_cfgs[arch])
    _cfg["input_shape"] = kwargs.get("input_shape", _cfg["input_shape"])
    _cfg["vocab"] = kwargs.get("vocab", _cfg["vocab"])

    kwargs["vocab"] = _cfg["vocab"]
    kwargs["input_shape"] = _cfg["input_shape"]

    feat_extractor = IntermediateLayerGetter(
        backbone_fn(pretrained_backbone),
        {layer: "features"},
    )
    model = MASTER(feat_extractor, cfg=_cfg, **kwargs)
    if pretrained:
        _ignore_keys = ignore_keys if _cfg["vocab"] != default_cfgs[arch]["vocab"] else None
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=_ignore_keys)

    return model


def master(pretrained: bool = False, **kwargs: Any) -> MASTER:
    return _master(
        "master",
        pretrained,
        magc_resnet31,
        "10",
        ignore_keys=[
            "decoder.embed.weight",
            "linear.weight",
            "linear.bias",
        ],
        **kwargs,
    )
