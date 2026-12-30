import re
import string
import unicodedata
from collections.abc import Sequence
from collections.abc import Sequence as SequenceType
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from PIL import Image

from runeocr.engine.io.image import get_img_shape
from runeocr.engine.utils.geometry import convert_to_relative_coords, extract_crops, extract_rcrops

from .vocabs import VOCABS

__all__ = [
    "translate",
    "tokenize_latex",
    "normalize_latex",
    "encode_string",
    "decode_sequence",
    "encode_sequences",
    "pre_transform_multiclass",
    "crop_bboxes_from_image",
    "convert_target_to_relative",
]

ImageTensor = TypeVar("ImageTensor")


def translate(
    input_string: str,
    vocab_name: str,
    unknown_char: str = "■",
) -> str:
    if VOCABS.get(vocab_name) is None:
        raise KeyError("output vocabulary must be in vocabs dictionary")

    translated = ""
    for char in input_string:
        if char not in VOCABS[vocab_name]:
            if char in string.whitespace:
                continue
            char = unicodedata.normalize("NFD", char).encode("ascii", "ignore").decode("ascii")
            if char == "" or char not in VOCABS[vocab_name]:
                char = unknown_char
        translated += char
    return translated


_LATEX_TOKEN = re.compile(r"\\(?:begin|end)\s*\{[a-zA-Z]+\*?\}|\\[a-zA-Z]+\*?|\\.|\S", re.DOTALL)


def tokenize_latex(latex: str) -> list[str]:
    tokens = []
    for tok in _LATEX_TOKEN.findall(latex):
        if tok.startswith(("\\begin", "\\end")):
            tok = re.sub(r"\s+", "", tok)
        elif len(tok) == 2 and tok[1].isspace():
            tok = "\\space"
        tokens.append(tok)
    return tokens


def normalize_latex(latex: str) -> str:
    return " ".join(tokenize_latex(latex))


@lru_cache(maxsize=32)
def _vocab_lookup_table(vocab: str | tuple[str, ...]) -> dict[str, int]:
    return {token: idx for idx, token in reversed(list(enumerate(vocab)))}


def _split_tokens(input_string: str, vocab: str | Sequence[str]) -> list[str]:
    return list(input_string) if isinstance(vocab, str) else input_string.split()


def encode_string(
    input_string: str,
    vocab: str | Sequence[str],
) -> list[int]:
    table = _vocab_lookup_table(vocab if isinstance(vocab, str) else tuple(vocab))
    tokens = _split_tokens(input_string, vocab)
    try:
        return [table[token] for token in tokens]
    except KeyError as e:
        missing = [token for token in tokens if token not in table]
        raise ValueError(
            f"Some characters cannot be found in 'vocab': {set(missing)}.\n"
            f"Please check the input string `{input_string}` and the vocabulary `{vocab}`"
        ) from e


def decode_sequence(
    input_seq: np.ndarray | SequenceType[int],
    mapping: str | Sequence[str],
) -> str:
    if not isinstance(input_seq, (Sequence, np.ndarray)):
        raise TypeError("Invalid sequence type")
    if isinstance(input_seq, np.ndarray) and not np.issubdtype(input_seq.dtype, np.integer):
        raise AssertionError("Input must be an array of int, with values between 0 and the mapping size")
    if len(input_seq) > 0 and (min(input_seq) < 0 or max(input_seq) >= len(mapping)):
        raise AssertionError("Input must be an array of int, with values between 0 and the mapping size")

    return ("" if isinstance(mapping, str) else " ").join(map(mapping.__getitem__, input_seq))


def encode_sequences(
    sequences: list[str],
    vocab: str | Sequence[str],
    target_size: int | None = None,
    eos: int = -1,
    sos: int | None = None,
    pad: int | None = None,
    dynamic_seq_length: bool = False,
) -> np.ndarray:
    if 0 <= eos < len(vocab):
        raise ValueError("argument 'eos' needs to be outside of vocab possible indices")

    encoded_seqs = [encode_string(seq, vocab) for seq in sequences]
    if not isinstance(target_size, int) or dynamic_seq_length:
        max_length = max((len(seq) for seq in encoded_seqs), default=0) + 1
        if isinstance(sos, int):
            max_length += 1
        if isinstance(pad, int):
            max_length += 1
        target_size = max_length if not isinstance(target_size, int) else min(max_length, target_size)

    if isinstance(pad, int):
        if 0 <= pad < len(vocab):
            raise ValueError("argument 'pad' needs to be outside of vocab possible indices")
        default_symbol = pad
    else:
        default_symbol = eos
    encoded_data: np.ndarray = np.full([len(sequences), target_size], default_symbol, dtype=np.int32)

    for idx, seq in enumerate(encoded_seqs):
        if isinstance(pad, int):
            seq.append(eos)
        encoded_data[idx, : min(len(seq), target_size)] = seq[: min(len(seq), target_size)]

    if isinstance(sos, int):
        if 0 <= sos < len(vocab):
            raise ValueError("argument 'sos' needs to be outside of vocab possible indices")
        encoded_data = np.roll(encoded_data, 1)
        encoded_data[:, 0] = sos

    return encoded_data


def convert_target_to_relative(
    img: ImageTensor, target: np.ndarray | dict[str, Any]
) -> tuple[ImageTensor, dict[str, Any] | np.ndarray]:
    if isinstance(target, np.ndarray):
        target = convert_to_relative_coords(target, get_img_shape(img))  # type: ignore[arg-type]
    else:
        target["boxes"] = convert_to_relative_coords(target["boxes"], get_img_shape(img))  # type: ignore[arg-type]
    return img, target


def crop_bboxes_from_image(img_path: str | Path, geoms: np.ndarray) -> list[np.ndarray]:
    with Image.open(img_path) as pil_img:
        img: np.ndarray = np.asarray(pil_img.convert("RGB"))
    if geoms.ndim == 3 and geoms.shape[1:] == (4, 2):
        return extract_rcrops(img, geoms.astype(dtype=int))
    if geoms.ndim == 2 and geoms.shape[1] == 4:
        return extract_crops(img, geoms.astype(dtype=int))
    raise ValueError("Invalid geometry format")


def pre_transform_multiclass(
    img, target: tuple[np.ndarray, list], class_names: list[str] | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    boxes = convert_to_relative_coords(target[0], get_img_shape(img))
    boxes_classes = target[1]
    keys = list(class_names) if class_names is not None else sorted(set(boxes_classes))
    boxes_dict: dict[str, list] = {k: [] for k in keys}
    for k, poly in zip(boxes_classes, boxes):
        if k not in boxes_dict:
            raise ValueError(f"unknown class '{k}', expected one of {keys}")
        boxes_dict[k].append(poly)
    return img, {
        k: np.stack(v, axis=0) if v else np.zeros((0, *boxes.shape[1:]), dtype=boxes.dtype)
        for k, v in boxes_dict.items()
    }
