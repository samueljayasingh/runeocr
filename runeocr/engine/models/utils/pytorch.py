import logging
from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any

import torch
import validators
from anyascii import anyascii
from torch import nn

from runeocr.engine.file_utils import requires_package
from runeocr.engine.utils.data import download_from_url, resolve_weights

__all__ = [
    "load_pretrained_params",
    "conv_sequence_pt",
    "set_device_and_dtype",
    "export_model_to_onnx",
    "add_whitelist",
    "_copy_tensor",
    "_bf16_to_float32",
    "_CompiledModule",
]

logger = logging.getLogger(__name__)

_CompiledModule = torch._dynamo.eval_frame.OptimizedModule


def _copy_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.clone().detach()


def _bf16_to_float32(x: torch.Tensor) -> torch.Tensor:
    return x.float() if x.dtype == torch.bfloat16 else x


def load_pretrained_params(
    model: nn.Module,
    path_or_url: str | None = None,
    hash_prefix: str | None = None,
    ignore_keys: list[str] | None = None,
    **kwargs: Any,
) -> None:
    if path_or_url is None:
        logger.warning("No model URL or Path provided, using default initialization.")
        return

    path_or_url = resolve_weights(path_or_url)
    archive_path = (
        download_from_url(path_or_url, hash_prefix=hash_prefix, cache_subdir="models", **kwargs)
        if validators.url(path_or_url)
        else path_or_url
    )

    state_dict = torch.load(archive_path, map_location="cpu", weights_only=True)

    if ignore_keys is not None and len(ignore_keys) > 0:
        for key in ignore_keys:
            if key in state_dict:
                state_dict.pop(key)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if any(k not in ignore_keys for k in missing_keys + unexpected_keys):
            raise ValueError(
                "Unable to load state_dict, due to non-matching keys.\n"
                + f"Unexpected keys: {unexpected_keys}\nMissing keys: {missing_keys}"
            )
    else:
        model.load_state_dict(state_dict)


def conv_sequence_pt(
    in_channels: int,
    out_channels: int,
    act: bool = False,
    bn: bool = False,
    activation: nn.Module | None = None,
    **kwargs: Any,
) -> list[nn.Module]:
    kwargs["bias"] = kwargs.get("bias", not bn)
    conv_seq: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, **kwargs)]

    if bn:
        conv_seq.append(nn.BatchNorm2d(out_channels))

    if act:
        conv_seq.append(nn.ReLU(inplace=True) if activation is None else activation)

    return conv_seq


def set_device_and_dtype(
    model: Any,
    batches: list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]],
    device: str | torch.device,
    dtype: torch.dtype,
) -> tuple[Any, list[torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]]:
    first = next(model.parameters(), None)
    if first is None or first.device != torch.device(device) or first.dtype != dtype:
        model = model.to(device=device, dtype=dtype)
    if isinstance(batches, tuple):
        return model, [
            (img.to(device=device, dtype=dtype), mask.to(device=device, dtype=torch.bool))
            for img, mask in zip(*batches)
        ]
    return model, [batch.to(device=device, dtype=dtype) for batch in batches]


def export_model_to_onnx(
    model: nn.Module,
    model_name: str,
    dummy_input: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    dynamo: bool = False,
    **kwargs: Any,
) -> str:
    is_tuple = isinstance(dummy_input, tuple)
    if input_names is None:
        input_names = ["input", "masks"] if is_tuple else ["input"]
    if output_names is None:
        output_names = ["logits", "pred_boxes"] if is_tuple else ["logits"]
    if dynamic_axes is None:
        dynamic_axes = {name: {0: "batch_size"} for name in [*input_names, *output_names]}

    if dynamo:
        requires_package("onnxscript", "`dynamo=True` requires onnxscript installed.")
        kwargs.setdefault("external_data", False)
        if (dummy_input[0] if is_tuple else dummy_input).shape[0] == 1:  # type: ignore[union-attr]
            dummy_input = (
                tuple(torch.cat([t, t]) for t in dummy_input)  # type: ignore[assignment]
                if is_tuple
                else torch.cat([dummy_input, dummy_input])  # type: ignore[list-item]
            )

    with nullcontext() if dynamo else torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,  # type: ignore[arg-type]
            f"{model_name}.onnx",
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            export_params=True,
            dynamo=dynamo,
            verbose=False,
            **kwargs,
        )
    if dynamo:
        _strip_onnx_node_metadata(f"{model_name}.onnx")
    logger.info(f"Model exported to {model_name}.onnx")
    return f"{model_name}.onnx"


def _strip_onnx_node_metadata(path: str) -> None:
    import onnx

    used: set[str] = set()

    def _strip(graph: onnx.GraphProto) -> None:
        for node in graph.node:
            del node.metadata_props[:]
            used.update(node.input)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _strip(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for subgraph in attr.graphs:
                        _strip(subgraph)

    model = onnx.load(path)
    _strip(model.graph)
    used.update(output.name for output in model.graph.output)
    unused = [init for init in model.graph.initializer if init.name not in used]
    for init in unused:
        model.graph.initializer.remove(init)
    onnx.save(model, path)


_RECOGNITION_PROJECTIONS: dict[str, str] = {
    "CRNN": "linear",
    "SAR": "decoder.output_dense",
    "MASTER": "linear",
    "ViTSTR": "head",
    "PARSeq": "head",
    "VIPTR": "head",
}


class WhitelistHandle:
    def __init__(self, handles: list[torch.utils.hooks.RemovableHandle]) -> None:
        self._handles = handles

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __enter__(self) -> "WhitelistHandle":
        return self

    def __exit__(self, *_: Any) -> None:
        self.remove()


def _recognition_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "vocab") and hasattr(model, "postprocessor"):
        return model
    reco_predictor = getattr(model, "reco_predictor", model)
    reco_model = getattr(reco_predictor, "model", None)
    if reco_model is None:
        raise TypeError(
            "Expected an ocr_predictor, kie_predictor, recognition_predictor or a recognition "
            f"model, but could not find a recognition model on {type(model).__name__}."
        )
    return reco_model


def _vocab_projections(model: nn.Module, vocab_size: int) -> list[nn.Linear]:
    path = _RECOGNITION_PROJECTIONS.get(type(model).__name__)
    if path is not None:
        layer: Any = model
        for part in path.split("."):
            layer = getattr(layer, part)
        if isinstance(layer, nn.Linear):
            return [layer]
    candidates = [
        module
        for module in model.modules()
        if isinstance(module, nn.Linear) and module.out_features in {vocab_size + 1, vocab_size + 2, vocab_size + 3}
    ]
    if not candidates:
        raise RuntimeError(f"Could not locate the vocabulary projection layer of {type(model).__name__}.")
    return candidates


def _anyascii_nearest_map(vocab: str, allowed: set[str]) -> dict[str, str]:
    by_translit: dict[str, str] = {}
    for char in vocab:
        if char not in allowed:
            continue
        key = anyascii(char)
        current = by_translit.get(key)
        if current is None or (char == anyascii(char) and current != anyascii(current)):
            by_translit[key] = char

    mapping: dict[str, str] = {}
    for char in vocab:
        if char in allowed:
            continue
        form = anyascii(char)
        target = by_translit.get(form) or by_translit.get(form.lower()) or by_translit.get(form[:1])
        if target is not None:
            mapping[char] = target
    return mapping


def _weights_nearest_map(vocab: str, allowed: set[str], projection: nn.Linear) -> dict[str, str]:
    vocab_size = len(vocab)
    rows = nn.functional.normalize(projection.weight.detach()[:vocab_size], dim=1)
    allowed_idx = [i for i, char in enumerate(vocab) if char in allowed]
    forbidden_idx = [i for i, char in enumerate(vocab) if char not in allowed]
    if not allowed_idx or not forbidden_idx:
        return {}
    similarity = rows[forbidden_idx] @ rows[allowed_idx].t()
    nearest = similarity.argmax(dim=1)
    return {vocab[forbidden_idx[k]]: vocab[allowed_idx[int(nearest[k])]] for k in range(len(forbidden_idx))}


def _keep_and_reassign(
    vocab: str, allowed: set[str], out_features: int, char_map: dict[str, str]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab_size = len(vocab)
    keep = torch.zeros(out_features, dtype=torch.bool)
    for idx, char in enumerate(vocab):
        keep[idx] = char in allowed
    keep[vocab_size] = True

    position = {char: idx for idx, char in enumerate(vocab)}
    src, dst = [], []
    for forbidden_char, allowed_char in char_map.items():
        src_idx, dst_idx = position.get(forbidden_char), position.get(allowed_char)
        if src_idx is not None and dst_idx is not None and not keep[src_idx] and allowed_char in allowed:
            src.append(src_idx)
            dst.append(dst_idx)
    return keep, torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)


def add_whitelist(
    model: nn.Module,
    vocabs: str | Iterable[str],
    *,
    strategy: str = "mask",
    mapping: str | dict[str, str] | None = None,
    verbose: bool = False,
) -> WhitelistHandle:
    if strategy not in {"mask", "nearest"}:
        raise ValueError(f"Unknown strategy {strategy!r}; expected 'mask' or 'nearest'.")
    if strategy == "mask" and mapping is not None:
        raise ValueError("The 'mapping' argument is only used with strategy='nearest'.")
    if isinstance(mapping, str) and mapping not in {"anyascii", "weights"}:
        raise ValueError(f"Unknown mapping {mapping!r}; expected 'anyascii', 'weights', a dict or None.")
    if mapping is not None and not isinstance(mapping, (str, dict)):
        raise ValueError("The 'mapping' argument must be None, 'anyascii', 'weights' or a dict.")

    allowed = set(vocabs) if isinstance(vocabs, str) else {char for vocab in vocabs for char in vocab}

    handles: list[torch.utils.hooks.RemovableHandle] = []
    reco_model = _recognition_model(model)
    vocab: str = reco_model.vocab  # type: ignore[assignment]
    vocab_size = len(vocab)
    if not any(char in allowed for char in vocab):
        raise ValueError(
            "The whitelist shares no character with the model's vocabulary; the model would "
            "be unable to predict anything."
        )

    base_map: dict[str, str] = {}
    if strategy == "nearest" and mapping != "weights":
        base_map = _anyascii_nearest_map(vocab, allowed)
        if isinstance(mapping, dict):
            base_map = {**base_map, **mapping}

    reassigned = 0
    for projection in _vocab_projections(reco_model, vocab_size):
        char_map = (
            _weights_nearest_map(vocab, allowed, projection)
            if strategy == "nearest" and mapping == "weights"
            else base_map
        )
        keep, src, dst = _keep_and_reassign(vocab, allowed, projection.out_features, char_map)
        reassigned = max(reassigned, src.numel())

        def _constrain_logits(
            _module: nn.Module,
            _inputs: Any,
            output: torch.Tensor,
            keep: torch.Tensor = keep,
            src: torch.Tensor = src,
            dst: torch.Tensor = dst,
        ):
            output = output.clone()
            if src.numel():
                values = output[..., src.to(output.device)]
                index = dst.to(output.device).view(*([1] * (output.dim() - 1)), -1).expand(*output.shape[:-1], -1)
                output.scatter_reduce_(-1, index, values, reduce="amax", include_self=True)
            output[..., ~keep.to(output.device)] = float("-inf")
            return output

        handles.append(projection.register_forward_hook(_constrain_logits))

    if verbose:  # pragma: no cover
        kept = sum(char in allowed for char in vocab)
        logger.info(
            f"add_whitelist: {type(reco_model).__name__} - kept {kept}/{vocab_size} vocabulary "
            f"characters, forbade {vocab_size - kept}"
            + (f", reassigned {reassigned} to a nearest allowed character." if strategy == "nearest" else ".")
        )

    return WhitelistHandle(handles)
