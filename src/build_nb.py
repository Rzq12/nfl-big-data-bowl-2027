"""percent-format .py -> .ipynb, then execute. build_nb.py SRC OUT.ipynb"""
import sys, re, nbformat as nf
from nbclient import NotebookClient
src, out = sys.argv[1:3]; cells = []
for b in re.split(r"(?m)^# %%", open(src).read())[1:]:
    head, _, body = b.partition("\n"); body = body.strip("\n")
    cells.append(nf.v4.new_markdown_cell("\n".join(re.sub(r"^# ?", "", l) for l in body.split("\n"))) if "[markdown]" in head else nf.v4.new_code_cell(body))
nb = nf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3").execute(); nf.write(nb, out)
for c in nb.cells:
    for o in c.get("outputs", []):
        if o.output_type == "stream": print(o.text.rstrip())
