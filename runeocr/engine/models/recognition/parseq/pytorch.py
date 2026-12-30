import math
from collections.abc import Callable
from copy import deepcopy
from itertools import permutations
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models._utils import IntermediateLayerGetter

from runeocr.engine.datasets import VOCABS
from runeocr.engine.models.modules.transformer import MultiHeadAttention, PositionwiseFeedForward

from ..._utils import ConfidenceAggregation, aggregate_confidence
from ...classification import vit_s
from ...utils import _bf16_to_float32, load_pretrained_params
from .base import _PARSeq, _PARSeqPostProcessor

__all__ = ["PARSeq", "parseq"]

default_cfgs: dict[str, dict[str, Any]] = {
    "parseq": {
        "mean": (0.694, 0.695, 0.693),
        "std": (0.299, 0.296, 0.301),
        "input_shape": (3, 32, 128),
        "vocab": VOCABS["french"],
        "url": "parseq-56125471.pt",
    },
}


class CharEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.sqrt(self.d_model) * self.embedding(x)


class PARSeqDecoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int = 12,
        ffd: int = 2048,
        ffd_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention = MultiHeadAttention(num_heads, d_model, dropout=dropout)
        self.cross_attention = MultiHeadAttention(num_heads, d_model, dropout=dropout)
        self.position_feed_forward = PositionwiseFeedForward(d_model, ffd * ffd_ratio, dropout, nn.GELU())

        self.query_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.content_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.feed_forward_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.output_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.attention_dropout = nn.Dropout(dropout)
        self.cross_attention_dropout = nn.Dropout(dropout)
        self.feed_forward_dropout = nn.Dropout(dropout)

    def project_content(self, content: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        content_norm = self.content_norm(content)
        return self.attention.project_kv(content_norm, content_norm)

    def forward(
        self,
        target,
        content,
        memory,
        target_mask: torch.Tensor | None = None,
        content_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        memory_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        keys_transposed: bool = False,
    ):
        query_norm = self.query_norm(target)
        if content_kv is None:
            content_kv = self.project_content(content)
        attend = self.attention.attend_transposed if keys_transposed else self.attention.attend
        target = target.clone() + self.attention_dropout(attend(query_norm, *content_kv, mask=target_mask))
        if memory_kv is None:
            memory_kv = self.cross_attention.project_kv(memory, memory)
        attend = self.cross_attention.attend_transposed if keys_transposed else self.cross_attention.attend
        target = target.clone() + self.cross_attention_dropout(attend(self.query_norm(target), *memory_kv))
        target = target.clone() + self.feed_forward_dropout(self.position_feed_forward(self.feed_forward_norm(target)))
        return self.output_norm(target)


class PARSeq(_PARSeq, nn.Module):
    def __init__(
        self,
        feature_extractor,
        vocab: str,
        embedding_units: int,
        max_length: int = 32,
        dropout_prob: float = 0.1,
        dec_num_heads: int = 12,
        dec_ff_dim: int = 384,
        dec_ffd_ratio: int = 4,
        input_shape: tuple[int, int, int] = (3, 32, 128),
        exportable: bool = False,
        cfg: dict[str, Any] | None = None,
        confidence_aggregation: ConfidenceAggregation = "mean",
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.exportable = exportable
        self.cfg = cfg
        self.max_length = max_length
        self.vocab_size = len(vocab)
        self.rng = np.random.default_rng()

        self.feat_extractor = feature_extractor
        self.decoder = PARSeqDecoder(embedding_units, dec_num_heads, dec_ff_dim, dec_ffd_ratio, dropout_prob)
        self.head = nn.Linear(embedding_units, self.vocab_size + 1)
        self.embed = CharEmbedding(self.vocab_size + 3, embedding_units)

        self.pos_queries = nn.Parameter(torch.Tensor(1, self.max_length + 1, embedding_units))
        self.dropout = nn.Dropout(p=dropout_prob)

        self.postprocessor = PARSeqPostProcessor(vocab=self.vocab, confidence_aggregation=confidence_aggregation)

        nn.init.trunc_normal_(self.pos_queries, std=0.02)
        for n, m in self.named_modules():
            if n.startswith("feat_extractor."):
                continue
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        if kwargs.get("ignore_keys") is None:
            kwargs["ignore_keys"] = []

        kwargs["ignore_keys"].extend([
            "decoder.attention_norm.weight",
            "decoder.attention_norm.bias",
            "decoder.cross_attention_norm.weight",
            "decoder.cross_attention_norm.bias",
        ])
        load_pretrained_params(self, path_or_url, **kwargs)

    def generate_permutations(self, seqlen: torch.Tensor) -> torch.Tensor:
        # Generates permutations of the target sequence.
        # Borrowed from https://github.com/baudm/parseq/blob/main/strhub/models/parseq/system.py
        # with small modifications

        max_num_chars = int(seqlen.max().item())
        perms = [torch.arange(max_num_chars, device=seqlen.device)]

        max_perms = math.factorial(max_num_chars) // 2
        num_gen_perms = min(3, max_perms)
        if max_num_chars < 5:
            if max_num_chars == 4:
                selector = [0, 3, 4, 6, 9, 10, 12, 16, 17, 18, 19, 21]
            else:
                selector = list(range(max_perms))
            perm_pool = torch.as_tensor(list(permutations(range(max_num_chars), max_num_chars)), device=seqlen.device)[
                selector
            ]
            perm_pool = perm_pool[1:]
            final_perms = torch.stack(perms)
            if len(perm_pool):
                i = self.rng.choice(len(perm_pool), size=num_gen_perms - len(final_perms), replace=False)
                final_perms = torch.cat([final_perms, perm_pool[i]])
        else:
            perms.extend([
                torch.randperm(max_num_chars, device=seqlen.device) for _ in range(num_gen_perms - len(perms))
            ])
            final_perms = torch.stack(perms)

        comp = final_perms.flip(-1)
        final_perms = torch.stack([final_perms, comp]).transpose(0, 1).reshape(-1, max_num_chars)

        sos_idx = torch.zeros(len(final_perms), 1, device=seqlen.device)
        eos_idx = torch.full((len(final_perms), 1), max_num_chars + 1, device=seqlen.device)
        combined = torch.cat([sos_idx, final_perms + 1, eos_idx], dim=1).int()
        if len(combined) > 1:
            combined[1, 1:] = max_num_chars + 1 - torch.arange(max_num_chars + 1, device=seqlen.device)
        return combined

    def generate_permutations_attention_masks(self, permutation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sz = permutation.shape[0]
        mask = torch.ones((sz, sz), device=permutation.device)

        for i in range(sz):
            query_idx = permutation[i]
            masked_keys = permutation[i + 1 :]
            mask[query_idx, masked_keys] = 0.0
        source_mask = mask[:-1, :-1].clone()
        mask[torch.eye(sz, dtype=torch.bool, device=permutation.device)] = 0.0
        target_mask = mask[1:, :-1]

        return source_mask.int(), target_mask.int()

    def decode(
        self,
        target: torch.Tensor,
        memory: torch.Tensor,
        target_mask: torch.Tensor | None = None,
        target_query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length = target.shape
        null_ctx = self.embed(target[:, :1])
        content = self.pos_queries[:, : sequence_length - 1] + self.embed(target[:, 1:])
        content = self.dropout(torch.cat([null_ctx, content], dim=1))
        if target_query is None:
            target_query = self.pos_queries[:, :sequence_length].expand(batch_size, -1, -1)
        target_query = self.dropout(target_query)
        return self.decoder(target_query, content, memory, target_mask)

    def decode_autoregressive(self, features: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
        max_length = max_len if max_len is not None else self.max_length
        max_length = min(max_length, self.max_length) + 1
        ys = torch.full(
            (features.size(0), max_length), self.vocab_size + 2, dtype=torch.long, device=features.device
        )
        ys[:, 0] = self.vocab_size + 1
        pos_queries = self.pos_queries[:, :max_length].expand(features.size(0), -1, -1)
        query_mask = (
            torch.tril(torch.ones((max_length, max_length), device=features.device), diagonal=0).to(dtype=torch.bool)
        ).int()

        if max_len is None and torch.compiler.is_exporting():
            return self._decode_autoregressive_loop(features, ys, pos_queries, query_mask)

        memory_kv = self.decoder.cross_attention.project_kv(features, features)
        content_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        pos_logits = []
        for i in range(max_length):
            content = self.embed(ys[:, i : i + 1])
            if i > 0:
                content = self.pos_queries[:, i - 1 : i] + content
            key, value = self.decoder.project_content(self.dropout(content))
            if content_kv is not None:
                key, value = torch.cat([content_kv[0], key], dim=2), torch.cat([content_kv[1], value], dim=2)
            content_kv = (key, value)
            tgt_out = self.decoder(
                self.dropout(pos_queries[:, i : i + 1]), None, None, content_kv=content_kv, memory_kv=memory_kv
            )
            pos_prob = self.head(tgt_out)
            pos_logits.append(pos_prob)

            if i + 1 < max_length:
                ys[:, i + 1] = pos_prob.squeeze().argmax(-1)

                if not self.exportable and max_len is None and (ys == self.vocab_size).any(dim=-1).all():
                    break

        logits = torch.cat(pos_logits, dim=1)

        sos = torch.full((features.size(0), 1), self.vocab_size + 1, dtype=torch.long, device=features.device)
        return self._refine(torch.cat([sos, logits[:, :-1].argmax(-1)], dim=1), features, pos_queries, query_mask)

    def _refine(
        self, ys: torch.Tensor, features: torch.Tensor, pos_queries: torch.Tensor, query_mask: torch.Tensor
    ) -> torch.Tensor:
        max_length = query_mask.shape[0]
        query_mask[torch.triu(torch.ones(max_length, max_length, dtype=torch.bool, device=features.device), 2)] = 1

        target_pad_mask = ~((ys == self.vocab_size).int().cumsum(-1) > 0).unsqueeze(1).unsqueeze(1)
        mask = (target_pad_mask.bool() & query_mask[:, : ys.shape[1]].bool()).int()
        return self.head(self.decode(ys, features, mask, target_query=pos_queries))

    def _decode_autoregressive_loop(
        self, features: torch.Tensor, ys: torch.Tensor, pos_queries: torch.Tensor, query_mask: torch.Tensor
    ) -> torch.Tensor:
        from torch._higher_order_ops.while_loop import while_loop

        decoder, length, eos = self.decoder, ys.shape[1], self.vocab_size
        heads, head_dim = decoder.attention.num_heads, decoder.attention.d_k
        positions = torch.arange(length, device=features.device).view(1, -1)
        memory_k, memory_v = decoder.cross_attention.project_kv(features, features)
        memory_kv = (memory_k.transpose(-2, -1).contiguous(), memory_v)
        content_pos = F.pad(self.pos_queries[:, : length - 1], (0, 0, 1, 0))

        def cond_fn(step: torch.Tensor, ys: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
            return (step < length) & ~(ys == eos).any(dim=-1).all()

        def body_fn(step: torch.Tensor, ys: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
            idx = step.view(1)
            content = self.embed(ys.index_select(1, idx)) + content_pos.index_select(1, idx)
            key, value = decoder.project_content(self.dropout(content))
            keys, values = keys.index_copy(3, idx, key.transpose(-2, -1)), values.index_copy(2, idx, value)
            query = self.dropout(self.pos_queries.index_select(1, idx).expand(ys.shape[0], -1, -1))
            tgt_out = decoder(
                query,
                None,
                None,
                (positions <= step).view(1, 1, 1, -1),
                content_kv=(keys, values),
                memory_kv=memory_kv,
                keys_transposed=True,
            )
            ys = torch.where(positions == step + 1, self.head(tgt_out)[:, 0].argmax(-1, keepdim=True), ys)
            return step + 1, ys, keys, values

        buffers = [
            features.new_zeros(features.size(0), heads, head_dim, length),
            features.new_zeros(features.size(0), heads, length, head_dim),
        ]
        step = torch.zeros((), dtype=torch.long, device=features.device)
        steps, ys, _, _ = while_loop(cond_fn, body_fn, (step, ys, *buffers))
        return self._refine(torch.where(positions < steps, ys, eos), features, pos_queries, query_mask)

    def forward(
        self,
        x: torch.Tensor,
        target: list[str] | None = None,
        return_model_output: bool = False,
        return_preds: bool = False,
    ) -> dict[str, Any]:
        features = self.feat_extractor(x)["features"]
        features = features[:, 1:, :]

        if self.training and target is None:
            raise ValueError("Need to provide labels during training")

        if target is not None:
            _gt, _seq_len = self.build_target(target)
            gt, seq_len = torch.from_numpy(_gt).to(dtype=torch.long).to(x.device), torch.tensor(_seq_len).to(x.device)
            gt = gt[:, : int(seq_len.max().item()) + 2]

            if self.training:
                tgt_perms = self.generate_permutations(seq_len)

                gt_in = gt[:, :-1]
                gt_out = gt[:, 1:]
                padding_mask = ~(
                    ((gt_in == self.vocab_size + 2) | (gt_in == self.vocab_size)).int().cumsum(-1) > 0
                ).unsqueeze(1).unsqueeze(1)

                loss = torch.tensor(0.0, device=features.device)
                loss_numel: int | float = 0
                n = (gt_out != self.vocab_size + 2).sum().item()
                for i, perm in enumerate(tgt_perms):
                    _, target_mask = self.generate_permutations_attention_masks(perm)
                    mask = (target_mask.bool() & padding_mask.bool()).int()

                    logits = self.head(self.decode(gt_in, features, mask)).flatten(end_dim=1)
                    loss += n * F.cross_entropy(logits, gt_out.flatten(), ignore_index=self.vocab_size + 2)
                    loss_numel += n
                    if i == 1:
                        gt_out = torch.where(gt_out == self.vocab_size, self.vocab_size + 2, gt_out)
                        n = (gt_out != self.vocab_size + 2).sum().item()

                loss /= loss_numel

            else:
                gt = gt[:, 1:]
                max_len = gt.shape[1] - 1
                logits = self.decode_autoregressive(features, max_len)
                loss = F.cross_entropy(logits.flatten(end_dim=1), gt.flatten(), ignore_index=self.vocab_size + 2)
        else:
            logits = self.decode_autoregressive(features)

        logits = _bf16_to_float32(logits)

        out: dict[str, Any] = {}
        if self.exportable:
            out["logits"] = logits
            return out

        if return_model_output:
            out["out_map"] = logits

        if target is None or return_preds:
            @torch.compiler.disable
            def _postprocess(logits: torch.Tensor) -> list[tuple[str, float]]:
                return self.postprocessor(logits)

            out["preds"] = _postprocess(logits)

        if target is not None:
            out["loss"] = loss

        return out


class PARSeqPostProcessor(_PARSeqPostProcessor):
    def __call__(
        self,
        logits: torch.Tensor,
    ) -> list[tuple[str, float]]:
        out_idxs = logits.argmax(-1)
        preds_prob = torch.softmax(logits, -1).max(dim=-1)[0].detach().cpu().numpy()

        word_values = [
            "".join(self._embedding[idx] for idx in encoded_seq).split("<eos>")[0]
            for encoded_seq in out_idxs.detach().cpu().numpy()
        ]
        probs = [
            aggregate_confidence(preds_prob[i, : len(word)], self.confidence_aggregation)
            for i, word in enumerate(word_values)
        ]

        return list(zip(word_values, probs))


def _parseq(
    arch: str,
    pretrained: bool,
    backbone_fn: Callable[[bool], nn.Module],
    layer: str,
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> PARSeq:
    _cfg = deepcopy(default_cfgs[arch])
    _cfg["vocab"] = kwargs.get("vocab", _cfg["vocab"])
    _cfg["input_shape"] = kwargs.get("input_shape", _cfg["input_shape"])
    patch_size = kwargs.get("patch_size", (4, 8))

    kwargs["vocab"] = _cfg["vocab"]
    kwargs["input_shape"] = _cfg["input_shape"]

    feat_extractor = IntermediateLayerGetter(
        backbone_fn(False, input_shape=_cfg["input_shape"], patch_size=patch_size),  # type: ignore[call-arg]
        {layer: "features"},
    )

    kwargs.pop("patch_size", None)
    kwargs.pop("pretrained_backbone", None)

    model = PARSeq(feat_extractor, cfg=_cfg, **kwargs)
    if pretrained:
        _ignore_keys = ignore_keys if _cfg["vocab"] != default_cfgs[arch]["vocab"] else None
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=_ignore_keys)

    return model


def parseq(pretrained: bool = False, **kwargs: Any) -> PARSeq:
    return _parseq(
        "parseq",
        pretrained,
        vit_s,
        "1",
        embedding_units=384,
        patch_size=(4, 8),
        ignore_keys=["embed.embedding.weight", "head.weight", "head.bias"],
        **kwargs,
    )
