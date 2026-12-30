import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models._utils import IntermediateLayerGetter

from runeocr.engine.datasets import LATEX_TOKENS

from ..._utils import ConfidenceAggregation, aggregate_confidence
from ...classification import hgnetv2_b4
from ...utils import _bf16_to_float32, load_pretrained_params
from .base import _FormulaNet, _FormulaNetPostProcessor

__all__ = ["FormulaNet", "formulanet"]

default_cfgs: dict[str, dict[str, Any]] = {
    "formulanet": {
        "mean": (0.7931, 0.7931, 0.7931),
        "std": (0.1738, 0.1738, 0.1738),
        "input_shape": (3, 256, 768),
        "vocab": LATEX_TOKENS,
        "url": "formulanet-66790059.pt",
    },
}


def _sincos_2d(height: int, width: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys = torch.arange(height, device=device, dtype=torch.float32)[:, None] * omega[None]
    xs = torch.arange(width, device=device, dtype=torch.float32)[:, None] * omega[None]
    pos_y = torch.cat([ys.sin(), ys.cos()], dim=1)[:, None].expand(height, width, 2 * quarter)
    pos_x = torch.cat([xs.sin(), xs.cos()], dim=1)[None].expand(height, width, 2 * quarter)
    pos = torch.cat([pos_y, pos_x], dim=-1).reshape(height * width, 4 * quarter)
    return F.pad(pos, (0, dim - 4 * quarter)).to(dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._split_heads(self.k_proj(x)), self._split_heads(self.v_proj(x))

    def forward(
        self, query: torch.Tensor, key_value: tuple[torch.Tensor, torch.Tensor], is_causal: bool = False
    ) -> torch.Tensor:
        q = self._split_heads(self.q_proj(query))
        out = F.scaled_dot_product_attention(
            q, *key_value, dropout_p=self.dropout if self.training else 0.0, is_causal=is_causal
        )
        return self.out_proj(out.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1))

    def attend_transposed(
        self, query: torch.Tensor, key_t: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        scores = torch.matmul(self._split_heads(self.q_proj(query)), key_t) * self.head_dim**-0.5
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        out = torch.matmul(scores.softmax(-1), value)
        return self.out_proj(out.transpose(1, 2).flatten(2))


class FormulaDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model)
        )
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory_kv: tuple[torch.Tensor, torch.Tensor],
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h = self.self_attn_norm(x)
        k, v = self.self_attn.project_kv(h)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        x = x + self.dropout(self.self_attn(h, (k, v), is_causal=cache is None))
        x = x + self.dropout(self.cross_attn(self.cross_attn_norm(x), memory_kv))
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x, (k, v)

    def decode_step(
        self,
        x: torch.Tensor,
        memory_kv_t: tuple[torch.Tensor, torch.Tensor],
        write_cache: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        h = self.self_attn_norm(x)
        k, v = self.self_attn.project_kv(h)
        keys_t, values, mask = write_cache(k.transpose(-2, -1), v)
        x = x + self.self_attn.attend_transposed(h, keys_t, values, mask)
        x = x + self.cross_attn.attend_transposed(self.cross_attn_norm(x), *memory_kv_t)
        return x + self.ffn(self.ffn_norm(x))


class FormulaNet(_FormulaNet, nn.Module):
    export_chunk_size: int = 64

    def __init__(
        self,
        feature_extractor: nn.Module,
        vocab: Sequence[str],
        d_model: int = 384,
        num_layers: int = 4,
        num_heads: int = 16,
        ffn_dim: int = 1536,
        max_length: int = 4096,
        max_decode_length: int = 2048,
        dropout_prob: float = 0.1,
        feat_channels: int = 2048,
        input_shape: tuple[int, int, int] = (3, 256, 768),
        exportable: bool = False,
        cfg: dict[str, Any] | None = None,
        confidence_aggregation: ConfidenceAggregation = "mean",
    ) -> None:
        super().__init__()
        self.vocab = list(vocab)
        self.vocab_size = len(self.vocab)
        self.max_length = max_length
        self.max_decode_length = max_decode_length
        self.d_model = d_model
        self.exportable = exportable
        self.cfg = cfg
        self.eos, self.sos, self.pad = self.vocab_size, self.vocab_size + 1, self.vocab_size + 2

        self.feat_extractor = feature_extractor
        self.feat_proj = nn.Linear(feat_channels, d_model)
        self.feat_norm = nn.LayerNorm(d_model)

        self.embed = nn.Embedding(self.vocab_size + 3, d_model, padding_idx=self.pad)
        self.pos_embed = nn.Embedding(max_length + 1, d_model)
        self.embed_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_prob)
        self.layers = nn.ModuleList([
            FormulaDecoderLayer(d_model, num_heads, ffn_dim, dropout_prob) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.vocab_size + 1)

        self.postprocessor = FormulaNetPostProcessor(vocab=self.vocab, confidence_aggregation=confidence_aggregation)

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

    def from_pretrained(self, path_or_url: str, **kwargs: Any) -> None:
        load_pretrained_params(self, path_or_url, **kwargs)

    def _decoder_layers(self) -> list[FormulaDecoderLayer]:
        return cast(list[FormulaDecoderLayer], list(self.layers))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feat_extractor(x)["features"]
        _, _, height, width = features.shape
        memory = self.feat_proj(features.flatten(2).transpose(1, 2))
        memory = memory + _sincos_2d(height, width, self.d_model, memory.device, memory.dtype)
        return self.feat_norm(memory)

    def _embed_tokens(self, tokens: torch.Tensor, start: int = 0) -> torch.Tensor:
        positions = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        x = math.sqrt(self.d_model) * self.embed(tokens) + self.pos_embed(positions)[None]
        return self.dropout(self.embed_norm(x))

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self._embed_tokens(tokens)
        for layer in self._decoder_layers():
            x, _ = layer(x, layer.cross_attn.project_kv(memory))
        return self.head(self.norm(x))

    @torch.no_grad()
    def decode_greedy(self, memory: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
        steps = min(self.max_decode_length if max_len is None else max_len, self.max_length) + 1
        if torch.compiler.is_exporting():
            return self._decode_greedy_loop(memory, steps)
        memory_kv = [layer.cross_attn.project_kv(memory) for layer in self._decoder_layers()]
        caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.layers)
        token = torch.full((memory.shape[0], 1), self.sos, dtype=torch.long, device=memory.device)
        done = torch.zeros(memory.shape[0], dtype=torch.bool, device=memory.device)
        logits = []
        for step in range(steps):
            x = self._embed_tokens(token, start=step)
            for idx, layer in enumerate(self.layers):
                x, caches[idx] = layer(x, memory_kv[idx], caches[idx])
            step_logits = self.head(self.norm(x))
            logits.append(step_logits)
            token = step_logits.argmax(-1)
            if not self.exportable:
                done |= token[:, 0] == self.eos
                if bool(done.all()):
                    break
        return torch.cat(logits, dim=1)

    def _decode_greedy_loop(self, memory: torch.Tensor, steps: int) -> torch.Tensor:
        from torch._higher_order_ops.while_loop import while_loop

        n, device = memory.shape[0], memory.device
        layers = self._decoder_layers()
        num_layers = len(layers)
        num_heads, head_dim = layers[0].self_attn.num_heads, layers[0].self_attn.head_dim
        memory_kv_t = []
        for layer in layers:
            key, value = layer.cross_attn.project_kv(memory)
            memory_kv_t.append((key.transpose(-2, -1).contiguous(), value))

        step = torch.zeros((), dtype=torch.long, device=device)
        token = torch.full((n, 1), self.sos, dtype=torch.long, device=device)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        past_keys: list[list[torch.Tensor]] = [[] for _ in layers]
        past_values: list[list[torch.Tensor]] = [[] for _ in layers]
        logits = []
        for start in range(0, steps, self.export_chunk_size):
            size = min(self.export_chunk_size, steps - start)
            offsets = torch.arange(size, device=device)
            chunk_keys = [list(keys) for keys in past_keys]
            chunk_values = [list(values) for values in past_values]

            def cond_fn(
                step: torch.Tensor, token: torch.Tensor, done: torch.Tensor, *buffers: torch.Tensor, end=start + size
            ):
                return (step < end) & ~done.all()

            def body_fn(
                step: torch.Tensor,
                token: torch.Tensor,
                done: torch.Tensor,
                *buffers: torch.Tensor,
                start=start,
                size=size,
                offsets=offsets,
                chunk_keys=chunk_keys,
                chunk_values=chunk_values,
            ):
                keys, values, chunk_logits = buffers[:num_layers], buffers[num_layers:-1], buffers[-1]
                local = (step - start).view(1)
                mask = (offsets <= step - start).view(1, 1, 1, size)
                if start > 0:
                    mask = torch.cat([torch.ones(1, 1, 1, start, dtype=torch.bool, device=mask.device), mask], dim=-1)
                new_keys, new_values = [], []
                x = self.embed_norm(math.sqrt(self.d_model) * self.embed(token) + self.pos_embed(step.view(1))[None])
                for idx, layer in enumerate(layers):
                    def write_cache(key_t: torch.Tensor, value: torch.Tensor, idx=idx):
                        new_keys.append(keys[idx].index_copy(3, local, key_t))
                        new_values.append(values[idx].index_copy(2, local, value))
                        if not chunk_keys[idx]:
                            return new_keys[-1], new_values[-1], mask
                        all_keys = torch.cat([*chunk_keys[idx], new_keys[-1]], dim=3)
                        all_values = torch.cat([*chunk_values[idx], new_values[-1]], dim=2)
                        return all_keys, all_values, mask

                    x = layer.decode_step(x, memory_kv_t[idx], write_cache)
                step_logits = self.head(self.norm(x))
                token = step_logits.argmax(-1)
                return (
                    step + 1,
                    token,
                    done | (token[:, 0] == self.eos),
                    *new_keys,
                    *new_values,
                    chunk_logits.index_copy(1, local, step_logits),
                )

            out = while_loop(
                cond_fn,
                body_fn,
                (
                    step,
                    token,
                    done,
                    *[memory.new_zeros(n, num_heads, head_dim, size) for _ in layers],
                    *[memory.new_zeros(n, num_heads, size, head_dim) for _ in layers],
                    memory.new_zeros(n, size, self.vocab_size + 1),
                ),
            )
            step, token, done = out[:3]
            for idx in range(num_layers):
                past_keys[idx].append(out[3 + idx])
                past_values[idx].append(out[3 + num_layers + idx])
            logits.append(out[-1])
        return torch.cat(logits, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        target: list[str] | None = None,
        return_model_output: bool = False,
        return_preds: bool = False,
    ) -> dict[str, Any]:
        memory = self.encode(x)

        if self.training and target is None:
            raise ValueError("Need to provide labels during training")

        loss = None
        if target is not None:
            _gt, _seq_len = self.build_target(target)
            gt = torch.from_numpy(_gt).to(dtype=torch.long, device=x.device)
            gt = gt[:, : max(_seq_len, default=0) + 2]
            logits = self.decode(gt[:, :-1], memory)
            loss = F.cross_entropy(logits.flatten(end_dim=1), gt[:, 1:].flatten(), ignore_index=self.pad)

        if target is None or return_preds:
            logits = self.decode_greedy(memory)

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

        if loss is not None:
            out["loss"] = loss

        return out


class FormulaNetPostProcessor(_FormulaNetPostProcessor):
    def __call__(self, logits: torch.Tensor) -> list[tuple[str, float]]:
        out_idxs = logits.argmax(-1).detach().cpu().numpy()
        probs = torch.softmax(logits, -1).max(dim=-1)[0].detach().float().cpu().numpy()
        eos = len(self.vocab)

        results: list[tuple[str, float]] = []
        for idxs, token_probs in zip(out_idxs, probs):
            ends = np.flatnonzero(idxs == eos)
            length = int(ends[0]) if ends.size > 0 else len(idxs)
            latex = " ".join(self.vocab[idx] for idx in idxs[:length])
            results.append((latex, aggregate_confidence(token_probs[:length], self.confidence_aggregation)))
        return results


def _formulanet(
    arch: str,
    pretrained: bool,
    backbone_fn: Callable[..., nn.Module],
    layer: str,
    pretrained_backbone: bool = True,
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> FormulaNet:
    pretrained_backbone = pretrained_backbone and not pretrained

    _cfg = deepcopy(default_cfgs[arch])
    _cfg["vocab"] = list(kwargs.get("vocab", _cfg["vocab"]))
    _cfg["input_shape"] = kwargs.get("input_shape", _cfg["input_shape"])

    kwargs["vocab"] = _cfg["vocab"]
    kwargs["input_shape"] = _cfg["input_shape"]

    backbone = backbone_fn(pretrained_backbone)
    feat_extractor = IntermediateLayerGetter(backbone, {layer: "features"})

    feat_channels = cast(list[int], backbone.channels)[-1]
    model = FormulaNet(feat_extractor, feat_channels=feat_channels, cfg=_cfg, **kwargs)
    if pretrained:
        _ignore_keys = ignore_keys if _cfg["vocab"] != default_cfgs[arch]["vocab"] else None
        model.from_pretrained(default_cfgs[arch]["url"], ignore_keys=_ignore_keys)

    return model


def formulanet(pretrained: bool = False, **kwargs: Any) -> FormulaNet:
    return _formulanet(
        "formulanet",
        pretrained,
        hgnetv2_b4,
        "4",
        ignore_keys=["embed.weight", "head.weight", "head.bias"],
        **kwargs,
    )
