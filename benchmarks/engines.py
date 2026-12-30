"""Compare RuneOCR with other OCR engines on the same pages and scoring as benchmarks/run.py.

Run each engine in an environment that has it installed, then draw the figure:

    python -m benchmarks.engines --engine tesseract --data /path/to/dataset
    uv run python -m benchmarks.engines --plot
"""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from benchmarks.run import CATEGORIES, add_logo, ground_truth, sample, scores, tokens

RESULTS = Path(__file__).parent / "engines.json"
LABELS = {
    "runeocr-fast": "RuneOCR fast",
    "runeocr-accurate": "RuneOCR accurate",
    "tesseract": "Tesseract",
    "easyocr": "EasyOCR",
    "paddleocr": "PaddleOCR",
}


def runeocr_engine(model: str):
    import runeocr

    def read(path: Path):
        page = runeocr.read(path, model=model, tables=False).pages[0]
        height, width = page.dimensions
        for block in page.blocks:
            for line in block.lines:
                for word in line.words:
                    (x0, y0), (x1, y1) = word.geometry[0], word.geometry[-1]
                    yield word.value, (x0 + x1) / 2 * width, (y0 + y1) / 2 * height

    return read, runeocr.__version__


def tesseract_engine():
    import pytesseract
    from PIL import Image

    def read(path: Path):
        data = pytesseract.image_to_data(
            Image.open(path).convert("RGB"), lang="eng", output_type=pytesseract.Output.DICT
        )
        for text, x, y, w, h in zip(data["text"], data["left"], data["top"], data["width"], data["height"]):
            yield text, x + w / 2, y + h / 2

    return read, str(pytesseract.get_tesseract_version())


def easyocr_engine():
    import easyocr
    import numpy as np
    from PIL import Image

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read(path: Path):
        for box, text, _ in reader.readtext(np.array(Image.open(path).convert("RGB"))):
            yield text, sum(p[0] for p in box) / 4, sum(p[1] for p in box) / 4

    return read, easyocr.__version__


def paddleocr_engine():
    import paddleocr

    model = paddleocr.PaddleOCR(
        lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False
    )

    def read(path: Path):
        for result in model.predict(str(path)):
            for text, poly in zip(result["rec_texts"], result["rec_polys"]):
                yield text, sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)

    return read, paddleocr.__version__


ENGINES = {
    "runeocr-fast": lambda: runeocr_engine("fast"),
    "runeocr-accurate": lambda: runeocr_engine("accurate"),
    "tesseract": tesseract_engine,
    "easyocr": easyocr_engine,
    "paddleocr": paddleocr_engine,
}


def evaluate(name: str, root: Path, per_category: int) -> None:
    read, version = ENGINES[name]()
    pages = sample(root, per_category)
    list(read(pages["form"][0]))  # warm up, not timed
    entry, seconds = {"version": version}, []
    for category, images in pages.items():
        hit = got = want = 0
        for image in images:
            truth, ignore = ground_truth(root, category, image)
            start = time.perf_counter()
            words = list(read(image))
            seconds.append(time.perf_counter() - start)
            found = Counter(
                token
                for text, x, y in words
                if not any(a <= x <= c and b <= y <= d for a, b, c, d in ignore)
                for token in tokens(text)
            )
            hit += sum((found & truth).values())
            got += sum(found.values())
            want += sum(truth.values())
        entry[category] = scores(hit, got, want)
    entry["f1"] = statistics.mean(entry[c]["f1"] for c in CATEGORIES)
    entry["seconds_per_page"] = statistics.median(seconds)
    report = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    report[name] = entry
    RESULTS.write_text(json.dumps(report, indent=2))
    print(
        name,
        version,
        " ".join(f"{entry[c]['f1']:.3f}" for c in CATEGORIES),
        f"avg={entry['f1']:.3f} {entry['seconds_per_page']:.2f}s/page",
        flush=True,
    )


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(RESULTS.read_text())
    ink, muted, red, grey, paper = "#0b0b0b", "#52514e", "#d7141a", "#8a8984", "#fcfcfb"
    names = sorted(report, key=lambda n: -report[n]["f1"])
    fig, (scatter, bars) = plt.subplots(1, 2, figsize=(13, 5), facecolor=paper, gridspec_kw={"width_ratios": [1, 1.25]})

    for name in names:
        x, y = report[name]["seconds_per_page"], report[name]["f1"]
        scatter.scatter(
            x, y, s=110, color=red if name.startswith("runeocr") else grey, edgecolors=paper, linewidths=2, zorder=3
        )
        scatter.annotate(LABELS[name], (x, y), xytext=(8, 6), textcoords="offset points", color=ink, fontsize=9)
    scatter.set_title("Accuracy against speed (up and left is better)", color=muted, fontsize=10, loc="left")
    scatter.set_xlabel("Seconds per page on CPU", color=muted, fontsize=9)
    scatter.set_ylabel("Word F1, average", color=muted, fontsize=9)
    scatter.set_xlim(0, max(report[n]["seconds_per_page"] for n in names) * 1.3)
    scatter.margins(y=0.15)
    scatter.grid(color="#e6e5df", linewidth=0.8)

    height = 0.8 / len(names)
    shades = dict(zip([n for n in names if not n.startswith("runeocr")], ("#55544f", "#8a8984", "#bdbcb4")))
    shades.update({"runeocr-accurate": red, "runeocr-fast": "#f08a8d"})
    for i, name in enumerate(names):
        rows = [j + (i - (len(names) - 1) / 2) * height for j in range(len(CATEGORIES))]
        values = [report[name][c]["f1"] for c in CATEGORIES]
        drawn = bars.barh(rows, values, height=height * 0.85, color=shades[name], label=LABELS[name])
        bars.bar_label(drawn, fmt="{:.2f}", padding=3, color=ink, fontsize=8)
    bars.set_yticks(range(len(CATEGORIES)), CATEGORIES.values())
    bars.invert_yaxis()
    bars.set_xlim(0, 1.12)
    bars.set_xticks([])
    bars.set_title("Word F1 by document type", color=muted, fontsize=10, loc="left")
    bars.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=ink)

    for ax in (scatter, bars):
        ax.set_facecolor(paper)
        ax.tick_params(length=0, labelcolor=ink, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
    bars.spines["bottom"].set_visible(False)
    fig.tight_layout(w_pad=3)
    figure = Path(__file__).parent / "engines.png"
    fig.savefig(figure, dpi=150)
    add_logo(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=ENGINES)
    parser.add_argument("--data", type=Path, help="folder of the unzipped dataset")
    parser.add_argument("--per-category", type=int, default=40)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.engine:
        if not args.data:
            parser.error("--data is required with --engine")
        evaluate(args.engine, args.data, args.per_category)
    if args.plot:
        plot()
