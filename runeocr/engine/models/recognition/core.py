import numpy as np

from runeocr.engine.datasets import encode_sequences
from runeocr.engine.models._utils import (
    ConfidenceAggregation,
    _confidence_aggregation_repr,
    _resolve_confidence_aggregation,
)
from runeocr.engine.utils.repr import NestedObject

__all__ = ["RecognitionPostProcessor", "RecognitionModel"]


class RecognitionModel(NestedObject):
    vocab: str
    max_length: int

    def build_target(
        self,
        gts: list[str],
    ) -> tuple[np.ndarray, list[int]]:
        encoded = encode_sequences(sequences=gts, vocab=self.vocab, target_size=self.max_length, eos=len(self.vocab))
        seq_len = [len(word) for word in gts]
        return encoded, seq_len


class RecognitionPostProcessor(NestedObject):
    def __init__(
        self,
        vocab: str,
        confidence_aggregation: ConfidenceAggregation = "mean",
    ) -> None:
        _resolve_confidence_aggregation(confidence_aggregation)
        self.vocab = vocab
        self.confidence_aggregation = confidence_aggregation
        self._embedding = list(self.vocab) + ["<eos>"]

    def extra_repr(self) -> str:
        return (
            f"vocab_size={len(self.vocab)}, "
            f"confidence_aggregation={_confidence_aggregation_repr(self.confidence_aggregation)}"
        )
