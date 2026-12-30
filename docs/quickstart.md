# Quick start

```python
import runeocr

doc = runeocr.read("report.pdf")  # a PDF or image, as a path or bytes

print(doc.render())  # plain text
print(doc.export_as_markdown())  # Markdown, tables included
data = doc.export()  # nested dict, ready for JSON
```

## Tables

```python
for page in doc.pages:
    for table in page.tables:
        print(table.to_grid())  # list of rows, each a list of cell strings
```

![Table cells being found and rebuilt as a grid](media/tables.gif)

## Check the result by eye

`synthesize()` draws a new page from what was read.

```python
from PIL import Image

Image.fromarray(doc.synthesize()[0]).show()
```

![Original page next to the rebuilt page](media/rebuild.png)
