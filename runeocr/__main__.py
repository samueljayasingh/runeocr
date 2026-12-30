"""Command line: `runeocr --input_path file.pdf --detect_tables --output file.md`."""

import sys

from runeocr.engine.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
