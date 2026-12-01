"""Собирает ноутбук <имя>.ipynb из <имя>.py (ячейки разделены `# %%`) и выполняет его.

    python notebooks/build.py                  # kursovaya: полный ноутбук курсовой
    python notebooks/build.py model            # model: только модель
    python notebooks/build.py model --no-run   # только собрать
"""
import re
import subprocess
import sys
from pathlib import Path

import nbformat

here = Path(__file__).parent
name = next((a for a in sys.argv[1:] if not a.startswith("--")), "kursovaya")
src = (here / f"{name}.py").read_text(encoding="utf-8")
cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = chunk.partition("\n")
    if head.strip().startswith("[markdown]"):
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                      "language_info": {"name": "python"}})
out = here / f"{name}.ipynb"
nbformat.write(nb, out)
print("собран", out)
if "--no-run" not in sys.argv:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=1800", str(out)], check=True, cwd=here)
    print("выполнен")
