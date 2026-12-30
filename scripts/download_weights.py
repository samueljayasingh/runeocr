"""Download model weights ahead of time into runeocr/models/engine (needs HF_TOKEN for the private weights repo).

Usage: python scripts/download_weights.py [arch ...]   (no args = the models RuneOCR uses)
"""

import sys
import traceback

from runeocr.engine.models.detection.zoo import ARCHS as DET
from runeocr.engine.models.detection.zoo import detection_predictor
from runeocr.engine.models.formula.zoo import ARCHS as FORMULA
from runeocr.engine.models.formula.zoo import formula_predictor
from runeocr.engine.models.layout.zoo import ARCHS as LAYOUT
from runeocr.engine.models.layout.zoo import layout_predictor
from runeocr.engine.models.recognition.zoo import ARCHS as RECO
from runeocr.engine.models.recognition.zoo import recognition_predictor
from runeocr.engine.models.table_structure.zoo import ARCHS as TABLE
from runeocr.engine.models.table_structure.zoo import table_predictor

GROUPS = [
    ("detection", DET, detection_predictor),
    ("recognition", RECO, recognition_predictor),
    ("layout", LAYOUT, layout_predictor),
    ("table", TABLE, table_predictor),
    ("formula", FORMULA, formula_predictor),
]


DEFAULT_ARCHS = {
    "db_mobilenet_v3_large", "crnn_mobilenet_v3_small",  # fast
    "db_resnet50", "parseq",  # accurate
    "lw_detr_s", "tablecenternet",  # layout and tables
}


def main(only: set[str]) -> int:
    failed = 0
    for kind, archs, build in GROUPS:
        for arch in archs:
            if arch not in only:
                continue
            try:
                build(arch, pretrained=True)
                print(f"ok   {kind}/{arch}", flush=True)
            except Exception:  # noqa: BLE001
                failed += 1
                print(f"FAIL {kind}/{arch}", flush=True)
                traceback.print_exc()
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(set(sys.argv[1:]) or DEFAULT_ARCHS) else 0)
