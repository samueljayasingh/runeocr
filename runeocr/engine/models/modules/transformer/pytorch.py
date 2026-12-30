# This module 'transformer.py' is inspired by https://github.com/wenwenyu/MASTER-pytorch and Decoder is borrowed

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["Decoder", "PositionalEncoding", "EncoderBlock", "MultiHeadAttention", "PositionwiseFeedForward"]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        x = x + self.pe[:, start : start + x.size(1)]  # type: ignore[index]
        return self.dropout(x)


def scaled_dot_product_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, None]:
    attn_mask = None if mask is None else mask != 0
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask), None


class PositionwiseFeedForward(nn.Sequential):
    def __init__(
        self, d_model: int, ffd: int, dropout: float = 0.1, activation_fct: Callable[[Any], Any] | None = None
    ) -> None:
        super().__init__(  # type: ignore[call-overload]
            nn.Linear(d_model, ffd),
            nn.ReLU() if activation_fct is None else activation_fct,
            nn.Dropout(p=dropout),
            nn.Linear(ffd, d_model),
            nn.Dropout(p=dropout),
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1, self.num_heads, self.d_k).transpose(1, 2)

    def project_kv(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._split_heads(self.linear_layers[1](key)), self._split_heads(self.linear_layers[2](value))

    def attend(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x, _ = scaled_dot_product_attention(self._split_heads(self.linear_layers[0](query)), key, value, mask=mask)
        x = x.transpose(1, 2).contiguous().view(query.size(0), -1, self.num_heads * self.d_k)
        return self.output_linear(x)

    def attend_transposed(
        self, query: torch.Tensor, key_t: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        scores = torch.matmul(self._split_heads(self.linear_layers[0](query)), key_t) * self.d_k**-0.5
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        x = torch.matmul(scores.softmax(-1), value)
        return self.output_linear(x.transpose(1, 2).flatten(2))

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask=None) -> torch.Tensor:
        return self.attend(query, *self.project_kv(key, value), mask=mask)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        d_model: int,
        dff: int,
        dropout: float,
        activation_fct: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__()

        self.num_layers = num_layers

        self.layer_norm_input = nn.LayerNorm(d_model, eps=1e-5)
        self.layer_norm_attention = nn.LayerNorm(d_model, eps=1e-5)
        self.layer_norm_output = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout = nn.Dropout(dropout)

        self.attention = nn.ModuleList([
            MultiHeadAttention(num_heads, d_model, dropout) for _ in range(self.num_layers)
        ])
        self.position_feed_forward = nn.ModuleList([
            PositionwiseFeedForward(d_model, dff, dropout, deepcopy(activation_fct))
            for _ in range(self.num_layers)
        ])

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        output = x

        for i in range(self.num_layers):
            normed_output = self.layer_norm_input(output)
            output = output + self.dropout(self.attention[i](normed_output, normed_output, normed_output, mask))
            normed_output = self.layer_norm_attention(output)
            output = output + self.dropout(self.position_feed_forward[i](normed_output))

        return self.layer_norm_output(output)


class Decoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        d_model: int,
        vocab_size: int,
        dropout: float = 0.2,
        dff: int = 2048,
        maximum_position_encoding: int = 50,
    ) -> None:
        super(Decoder, self).__init__()
        self.num_layers = num_layers
        self.d_model = d_model

        self.layer_norm_input = nn.LayerNorm(d_model, eps=1e-5)
        self.layer_norm_masked_attention = nn.LayerNorm(d_model, eps=1e-5)
        self.layer_norm_attention = nn.LayerNorm(d_model, eps=1e-5)
        self.layer_norm_output = nn.LayerNorm(d_model, eps=1e-5)

        self.dropout = nn.Dropout(dropout)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout, maximum_position_encoding)

        self.attention = nn.ModuleList([
            MultiHeadAttention(num_heads, d_model, dropout) for _ in range(self.num_layers)
        ])
        self.source_attention = nn.ModuleList([
            MultiHeadAttention(num_heads, d_model, dropout) for _ in range(self.num_layers)
        ])
        self.position_feed_forward = nn.ModuleList([
            PositionwiseFeedForward(d_model, dff, dropout) for _ in range(self.num_layers)
        ])

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        source_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        cache: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        start = 0 if not cache else cache[0]["self"][0].size(2)
        tgt = self.embed(tgt) * math.sqrt(self.d_model)
        output = self.positional_encoding(tgt, start)

        for i in range(self.num_layers):
            self_attention = cast(MultiHeadAttention, self.attention[i])
            source_attention = cast(MultiHeadAttention, self.source_attention[i])
            normed_output = self.layer_norm_input(output)
            if cache is None:
                attended = self_attention(normed_output, normed_output, normed_output, target_mask)
            else:
                if len(cache) <= i:
                    cache.append({"source": source_attention.project_kv(memory, memory)})
                key, value = self_attention.project_kv(normed_output, normed_output)
                if "self" in cache[i]:
                    key = torch.cat([cache[i]["self"][0], key], dim=2)
                    value = torch.cat([cache[i]["self"][1], value], dim=2)
                cache[i]["self"] = (key, value)
                attended = self_attention.attend(normed_output, key, value, target_mask)
            output = output + self.dropout(attended)

            normed_output = self.layer_norm_masked_attention(output)
            if cache is None:
                attended = source_attention(normed_output, memory, memory, source_mask)
            else:
                attended = source_attention.attend(normed_output, *cache[i]["source"], source_mask)
            output = output + self.dropout(attended)
            normed_output = self.layer_norm_attention(output)
            output = output + self.dropout(self.position_feed_forward[i](normed_output))

        return self.layer_norm_output(output)

    def decode_step(
        self,
        token: torch.Tensor,
        step: torch.Tensor,
        source_kv: list[tuple[torch.Tensor, torch.Tensor]],
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        idx = step.view(1)
        pe = cast(torch.Tensor, self.positional_encoding.pe)
        output = self.embed(token) * math.sqrt(self.d_model) + pe.index_select(1, idx)
        mask = (torch.arange(values[0].shape[2], device=token.device) <= step).view(1, 1, 1, -1)
        new_keys, new_values = [], []
        for i in range(self.num_layers):
            self_attention = cast(MultiHeadAttention, self.attention[i])
            source_attention = cast(MultiHeadAttention, self.source_attention[i])
            normed_output = self.layer_norm_input(output)
            key, value = self_attention.project_kv(normed_output, normed_output)
            new_keys.append(keys[i].index_copy(3, idx, key.transpose(-2, -1)))
            new_values.append(values[i].index_copy(2, idx, value))
            output = output + self_attention.attend_transposed(normed_output, new_keys[-1], new_values[-1], mask)
            normed_output = self.layer_norm_masked_attention(output)
            output = output + source_attention.attend_transposed(normed_output, *source_kv[i])
            output = output + self.position_feed_forward[i](self.layer_norm_attention(output))
        return self.layer_norm_output(output), new_keys, new_values
