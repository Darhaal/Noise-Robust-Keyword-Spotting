"""Assemble MTH5320_Project2.ipynb from the percent-format part files in this folder.

Cells start with "# %%" (code) or "# %% [markdown]" (markdown, every line prefixed with "# ").
Usage: python build.py [--keep-outputs] [part files ...]   (default: every part*.py in name order)

--keep-outputs copies the outputs of every code cell whose source is unchanged from the current notebook, so a
text-only edit does not need a new execution. Changed code cells are left empty.
"""
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "MTH5320_Project2.ipynb"


def parse(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "markdown":
            body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif body.strip():
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.split("\n"):
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


args = sys.argv[1:]
keep = "--keep-outputs" in args
parts = [Path(p) for p in args if p != "--keep-outputs"] or sorted(HERE.glob("part*.py"))
nb = nbformat.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
for p in parts:
    nb.cells.extend(parse(p.read_text(encoding="utf-8")))
note = ""
if keep:
    old_nb = nbformat.read(OUT, as_version=4)
    nb.metadata = old_nb.metadata
    old = {c.source: c for c in old_nb.cells if c.cell_type == "code"}
    code = [c for c in nb.cells if c.cell_type == "code"]
    for c in code:
        if c.source in old:
            c.outputs, c.execution_count = old[c.source].outputs, old[c.source].execution_count
    missing = sum(c.source not in old for c in code)
    note = f", outputs kept ({missing} code cell(s) changed and left empty)"
nbformat.write(nb, OUT)
print(f"{OUT.name}: {len(nb.cells)} cells ({sum(c.cell_type == 'code' for c in nb.cells)} code) from {len(parts)} parts"
      + note)
