from collections.abc import Sequence

import numpy as np

from runeocr.engine.datasets import encode_sequences, normalize_latex
from runeocr.engine.utils.repr import NestedObject

from ..._utils import ConfidenceAggregation, _confidence_aggregation_repr, _resolve_confidence_aggregation

__all__ = ["_FormulaNet", "_FormulaNetPostProcessor"]


class _FormulaNet:
    vocab: list[str]
    max_length: int

    def build_target(self, gts: list[str]) -> tuple[np.ndarray, list[int]]:
        normalized = [normalize_latex(gt) for gt in gts]
        encoded = encode_sequences(
            sequences=normalized,
            vocab=self.vocab,
            target_size=self.max_length + 2,
            eos=len(self.vocab),
            sos=len(self.vocab) + 1,
            pad=len(self.vocab) + 2,
            dynamic_seq_length=True,
        )
        seq_len = [len(label.split()) for label in normalized]
        return encoded, seq_len


class _FormulaNetPostProcessor(NestedObject):
    def __init__(
        self,
        vocab: Sequence[str],
        confidence_aggregation: ConfidenceAggregation = "mean",
    ) -> None:
        _resolve_confidence_aggregation(confidence_aggregation)
        self.vocab = list(vocab)
        self.confidence_aggregation = confidence_aggregation

    def extra_repr(self) -> str:
        return (
            f"vocab_size={len(self.vocab)}, "
            f"confidence_aggregation={_confidence_aggregation_repr(self.confidence_aggregation)}"
        )
