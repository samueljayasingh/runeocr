import argparse
import json
import platform
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
CATEGORIES = {"invoice": "Receipts", "form": "Scanned forms", "real_life": "Street photos"}

DETECTORS = ["db_mobilenet_v3_large", "db_resnet50", "fast_tiny", "fast_base", "linknet_resnet18", "linknet_resnet50"]
RECOGNIZERS = [
    "crnn_mobilenet_v3_small",
    "crnn_vgg16_bn",
    "viptr_tiny",
    "vitstr_small",
    "sar_resnet31",
    "master",
    "parseq",
]
PRESETS = {"fast": ("db_mobilenet_v3_large", "crnn_mobilenet_v3_small"), "accurate": ("fast_base", "parseq")}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ground_truth(root: Path, category: str, image: Path) -> tuple[Counter, list]:
    words, ignore = [], []
    name = f"poly_gt_{image.stem}.txt" if category == "real_life" else f"{image.stem}.json"
    label = next((root / category).glob(f"*/annotations/{name}"))
    if category == "real_life":
        raw = label.read_text(errors="replace")
        pattern = r"x: \[\[(.*?)\]\],\s*y: \[\[(.*?)\]\].*?transcriptions: \[u?(['\"])(.*?)\3\]"
        for xs, ys, _, text in re.findall(pattern, raw, re.DOTALL):
            if text == "#":
                x, y = [int(v) for v in xs.split()], [int(v) for v in ys.split()]
                ignore.append((min(x), min(y), max(x), max(y)))
            else:
                words += tokens(text)
    else:
        data = json.loads(label.read_text(encoding="utf-8-sig"))
        if category == "form":
            words = [t for entry in data["form"] for w in entry["words"] for t in tokens(w["text"])]
        else:
            words = [t for box in data["ocr_boxes"] for t in tokens(box["text"])]
    return Counter(words), ignore


def predicted(page, ignore: list) -> Counter:
    height, width = page.dimensions
    found = []
    for block in page.blocks:
        for line in block.lines:
            for word in line.words:
                (x0, y0), (x1, y1) = word.geometry[0], word.geometry[-1]
                cx, cy = (x0 + x1) / 2 * width, (y0 + y1) / 2 * height
                if not any(a <= cx <= c and b <= cy <= d for a, b, c, d in ignore):
                    found += tokens(word.value)
    return Counter(found)


def sample(root: Path, per_category: int) -> dict[str, list[Path]]:
    pages = {}
    for category in CATEGORIES:
        images = sorted((root / category / "test" / "images").iterdir())
        pages[category] = sorted(random.Random(0).sample(images, min(per_category, len(images))))
    return pages


def scores(hit: int, got: int, want: int) -> dict[str, float]:
    precision, recall = hit / max(got, 1), hit / max(want, 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-9)}


def evaluate(root: Path, pages: dict, det: str, reco: str) -> dict:
    from runeocr.engine.io import DocumentFile
    from runeocr.engine.models import ocr_predictor

    model = ocr_predictor(det, reco, pretrained=True)
    model(DocumentFile.from_images(pages["form"][0]))
    result, seconds = {}, []
    for category, images in pages.items():
        hit = got = want = 0
        for image in images:
            truth, ignore = ground_truth(root, category, image)
            array = DocumentFile.from_images(image)
            start = time.perf_counter()
            doc = model(array)
            seconds.append(time.perf_counter() - start)
            found = predicted(doc.pages[0], ignore)
            hit += sum((found & truth).values())
            got += sum(found.values())
            want += sum(truth.values())
        result[category] = scores(hit, got, want)
    result["f1"] = statistics.mean(result[c]["f1"] for c in CATEGORIES)
    result["seconds_per_page"] = statistics.median(seconds)
    return result


def run(root: Path, per_category: int) -> None:
    import torch

    pages = sample(root, per_category)
    pairs = dict.fromkeys(
        [(d, "parseq") for d in DETECTORS] + [("db_resnet50", r) for r in RECOGNIZERS] + list(PRESETS.values())
    )
    cpu = platform.processor() or platform.machine()
    try:
        cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text()).group(1)
    except (OSError, AttributeError):
        pass
    report = {
        "cpu": cpu,
        "threads": torch.get_num_threads(),
        "pages": {c: len(p) for c, p in pages.items()},
        "runs": [],
    }
    for det, reco in pairs:
        entry = {"det": det, "reco": reco, **evaluate(root, pages, det, reco)}
        report["runs"].append(entry)
        (HERE / "results.json").write_text(json.dumps(report, indent=2))
        print(f"{det:24} {reco:24} f1={entry['f1']:.3f}  {entry['seconds_per_page']:.2f}s/page", flush=True)


def add_logo(path: Path) -> None:
    from PIL import Image

    chart = Image.open(path).convert("RGB")
    logo = Image.open(HERE.parent / "docs" / "media" / "logo.png").convert("RGB")
    height = 110
    logo = logo.resize((round(logo.width * height / logo.height), height), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (chart.width, chart.height + height), logo.getpixel((2, 2)))
    out.paste(logo, (0, 0))
    out.paste(chart, (0, height))
    out.save(path)


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads((HERE / "results.json").read_text())
    ink, muted, blue = "#0b0b0b", "#52514e", "#2a78d6"

    def chart(name: str, title: str, key: str, fixed_key: str, fixed: str, names: list[str]) -> None:
        runs = {r[key]: r for r in report["runs"] if r[fixed_key] == fixed}
        names = sorted((n for n in names if n in runs), key=lambda n: runs[n]["f1"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.46 * len(names) + 1.4), sharey=True, facecolor="#fcfcfb")
        panels = [
            ("Word F1 (higher is better)", [runs[n]["f1"] for n in names], "{:.3f}"),
            ("Seconds per page on CPU (lower is better)", [runs[n]["seconds_per_page"] for n in names], "{:.2f}s"),
        ]
        for ax, (label, values, fmt) in zip(axes, panels):
            bars = ax.barh(names, values, height=0.62, color=blue)
            ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4, color=ink, fontsize=9)
            ax.set_title(label, color=muted, fontsize=10, loc="left")
            ax.set_xlim(0, max(values) * 1.18)
            ax.set_xticks([])
            ax.tick_params(length=0, labelcolor=ink, labelsize=9)
            ax.set_facecolor("#fcfcfb")
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color("#c3c2b7")
        fig.suptitle(title, color=ink, fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(HERE / name, dpi=150)
        plt.close(fig)
        add_logo(HERE / name)

    chart("detection.png", "Text detection models (recognition: parseq)", "det", "reco", "parseq", DETECTORS)
    chart(
        "recognition.png", "Text recognition models (detection: db_resnet50)", "reco", "det", "db_resnet50", RECOGNIZERS
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="folder of the unzipped dataset")
    parser.add_argument("--per-category", type=int, default=40)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        if not args.data:
            parser.error("--data is required unless --plot-only is given")
        run(args.data, args.per_category)
    plot()
