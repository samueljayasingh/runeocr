import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import runeocr

OUT = Path(__file__).resolve().parents[1] / "docs" / "media"
FONTS = Path("/usr/share/fonts/truetype/dejavu")
INK, MUTED, BLUE, ORANGE, PAPER, PANEL, LINE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#ffffff", "#fcfcfb", "#c3c2b7"
ROWS = [("Region", "Orders", "Revenue", "Growth"), ("North", "1,204", "48,310", "12.4%"),
        ("South", "986", "39,875", "8.1%"), ("East", "1,532", "61,020", "15.7%"), ("West", "874", "33,590", "4.9%")]


def font(size: int, name: str = "DejaVuSans") -> ImageFont.FreeTypeFont:
    path = FONTS / f"{name}.ttf"
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size)


def report_page() -> Image.Image:
    im = Image.new("RGB", (1000, 760), PAPER)
    draw = ImageDraw.Draw(im)
    draw.text((70, 50), "Quarterly Sales Report", fill="black", font=font(44, "DejaVuSerif-Bold"))
    for i, line in enumerate(("Sales grew in every region this quarter. The eastern region led",
                              "the increase, while the western region grew more slowly than",
                              "planned. The table below lists the totals for each region.")):
        draw.text((70, 140 + 36 * i), line, fill="black", font=font(23, "DejaVuSerif"))
    for r, row in enumerate(ROWS):
        for c, cell in enumerate(row):
            x, y = 70 + c * 215, 300 + r * 62
            draw.rectangle((x, y, x + 215, y + 62), outline="black", width=2)
            draw.text((x + 18, y + 16), cell, fill="black", font=font(25, "DejaVuSans-Bold" if r == 0 else "DejaVuSans"))
    draw.text((70, 660), "Figures are unaudited and may change.", fill="black", font=font(21, "DejaVuSerif"))
    return im


def pixels(geometry, size) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = geometry[0], geometry[-1]
    return x0 * size[0], y0 * size[1], x1 * size[0], y1 * size[1]


def png(im: Image.Image) -> bytes:
    buffer = io.BytesIO()
    im.save(buffer, format="PNG")
    return buffer.getvalue()


def save_gif(name: str, frames: list[Image.Image], step: int, hold: int = 2500) -> None:
    frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for f in frames]
    durations = [step] * (len(frames) - 1) + [hold]
    frames[0].save(OUT / name, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def split_screen(left: Image.Image, title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    frame = Image.new("RGB", (1500, 820), PANEL)
    draw = ImageDraw.Draw(frame)
    frame.paste(left, (20, 40))
    draw.rectangle((20, 40, 1020, 800), outline=LINE)
    draw.text((20, 10), "Input page", fill=MUTED, font=font(18))
    draw.text((1044, 10), title, fill=MUTED, font=font(18))
    return frame, draw


def reading_gif(page: Image.Image, result) -> None:
    lines = [line for block in result.blocks for line in block.lines]
    total = sum(len(line.words) for line in lines)
    frames = []
    for shown in [*range(0, total, 2), total]:
        left = page.copy()
        boxes = ImageDraw.Draw(left)
        texts, count = [], 0
        for line in lines:
            words = line.words[: max(shown - count, 0)]
            count += len(line.words)
            for word in words:
                boxes.rectangle(pixels(word.geometry, page.size), outline=BLUE, width=2)
            if words:
                texts.append(" ".join(w.value for w in words))
        frame, draw = split_screen(left, "Recognised text")
        y = 50
        for text in texts[-24:]:
            while text:
                cut = len(text)
                while draw.textlength(text[:cut], font=font(17)) > 430:
                    cut = text.rfind(" ", 0, cut)
                draw.text((1044, y), text[:cut], fill=INK, font=font(17))
                y, text = y + 27, text[cut:].strip()
        frames.append(frame)
    save_gif("reading.gif", frames, step=110)


def table_gif(page: Image.Image, result) -> None:
    table = result.tables[0]
    grid = table.to_grid()
    frames = []
    for shown in range(len(table.cells) + 1):
        left = page.copy()
        boxes = ImageDraw.Draw(left)
        filled = set()
        for cell in table.cells[:shown]:
            boxes.rectangle(pixels(cell.geometry, page.size), outline=ORANGE, width=4)
            filled.add((cell.row_start, cell.col_start))
        frame, draw = split_screen(left, "Rebuilt table")
        width = 430 // table.num_cols
        for r in range(table.num_rows):
            for c in range(table.num_cols):
                x, y = 1044 + c * width, 300 + r * 48
                draw.rectangle((x, y, x + width, y + 48), outline=LINE)
                if (r, c) in filled:
                    draw.text((x + 10, y + 13), grid[r][c], fill=INK, font=font(17))
        frames.append(frame)
    save_gif("tables.gif", frames, step=180)


def api_gif(markdown: str) -> None:
    command = '$ curl -F file=@report.png "localhost:8001/ocr?model=accurate&format=markdown"'
    reply = markdown.splitlines()

    def frame(typed: str, lines: list[str]) -> Image.Image:
        im = Image.new("RGB", (1000, 560), "#16161a")
        draw = ImageDraw.Draw(im)
        for i, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
            draw.ellipse((20 + 26 * i, 16, 34 + 26 * i, 30), fill=color)
        draw.text((20, 52), typed, fill="#7ee787", font=font(16, "DejaVuSansMono"))
        for i, line in enumerate(lines):
            draw.text((20, 92 + 27 * i), line, fill="#e6e6e6", font=font(16, "DejaVuSansMono"))
        return im

    frames = [frame(command[:n], []) for n in range(2, len(command), 3)]
    frames += [frame(command, reply[:n]) for n in range(len(reply) + 1)]
    save_gif("api.gif", frames, step=70)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    page = report_page()
    doc = runeocr.read(png(page), model="accurate")
    reading_gif(page, doc.pages[0])
    table_gif(page, doc.pages[0])
    api_gif(doc.export_as_markdown())
    rebuilt = Image.fromarray(doc.synthesize()[0])
    pair = Image.new("RGB", (page.width * 2 + 60, page.height + 60), PANEL)
    draw = ImageDraw.Draw(pair)
    for x, title, im in ((20, "Original", page), (page.width + 40, "Rebuilt from the OCR result", rebuilt)):
        draw.text((x, 12), title, fill=MUTED, font=font(20))
        pair.paste(im, (x, 40))
        draw.rectangle((x, 40, x + im.width, 40 + im.height), outline=LINE)
    pair.save(OUT / "rebuild.png")
