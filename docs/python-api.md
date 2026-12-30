# Python API

## `runeocr.read`

```python
runeocr.read(source, *, model="fast", tables=True)
```

| Argument | Meaning |
|---|---|
| `source` | Path to a PDF or image, or the file's bytes |
| `model` | `"fast"` or `"accurate"` |
| `tables` | Also detect the page layout and table structure |

Returns a document. It raises `ValueError` for an unknown model or an input that is not a readable PDF or image,
and `FileNotFoundError` for a missing file. A PDF over the page limit also raises a `ValueError`.

## The document

A document holds `pages`; a page holds `blocks`, `tables` and `layout`; a block holds `lines`; a line holds `words`.
A word has `value`, `confidence` and `geometry`, with coordinates given as fractions of the page size.

```python
for page in doc.pages:
    for block in page.blocks:
        for line in block.lines:
            for word in line.words:
                print(word.value, word.confidence, word.geometry)
```

| Method | Returns |
|---|---|
| `render()` | Plain text |
| `export_as_markdown()` | Markdown |
| `export_as_html()` | HTML |
| `export()` | A nested dict |
