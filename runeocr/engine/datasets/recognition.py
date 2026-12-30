import json
import os
from pathlib import Path
from typing import Any

from .datasets import AbstractDataset

__all__ = ["RecognitionDataset"]


class RecognitionDataset(AbstractDataset):
    def __init__(
        self,
        img_folder: str,
        labels_path: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(img_folder, **kwargs)

        self.data: list[tuple[str, str]] = []
        with open(labels_path, encoding="utf-8") as f:
            labels = json.load(f)

        for img_name, label in labels.items():
            if not os.path.exists(os.path.join(self.root, img_name)):
                raise FileNotFoundError(f"unable to locate {os.path.join(self.root, img_name)}")

            self.data.append((img_name, label))

    def merge_dataset(self, ds: AbstractDataset) -> None:
        self.data = [(str(Path(self.root).absolute().joinpath(img_path)), label) for img_path, label in self.data]
        self.root = Path("/")
        for img_path, label in ds.data:
            self.data.append((str(Path(ds.root).absolute().joinpath(img_path)), label))
