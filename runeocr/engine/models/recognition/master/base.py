import numpy as np

from ....datasets import encode_sequences
from ..._utils import ConfidenceAggregation
from ..core import RecognitionPostProcessor


class _MASTER:
    vocab: str
    max_length: int

    def build_target(
        self,
        gts: list[str],
    ) -> tuple[np.ndarray, list[int]]:
        encoded = encode_sequences(
            sequences=gts,
            vocab=self.vocab,
            target_size=self.max_length,
            eos=len(self.vocab),
            sos=len(self.vocab) + 1,
            pad=len(self.vocab) + 2,
        )
        seq_len = [len(word) for word in gts]
        return encoded, seq_len


class _MASTERPostProcessor(RecognitionPostProcessor):
    def __init__(
        self,
        vocab: str,
        confidence_aggregation: ConfidenceAggregation = "min",
    ) -> None:
        super().__init__(vocab, confidence_aggregation)
        self._embedding = list(vocab) + ["<eos>"] + ["<sos>"] + ["<pad>"]
