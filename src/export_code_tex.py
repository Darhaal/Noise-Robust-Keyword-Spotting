"""Write ../report/code/notebook_code.tex: every code cell of the notebook, grouped by notebook section.

Usage: python export_code_tex.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "code" / "notebook_code.tex"

out = []
for part in sorted(HERE.glob("part*.py")):
    text = part.read_text(encoding="utf-8")
    heads = re.findall(r"^# %%.*$", text, flags=re.M)
    bodies = re.split(r"^# %%.*$", text, flags=re.M)[1:]
    for head, body in zip(heads, bodies):
        if "[markdown]" in head:
            for title in re.findall(r"^# ## (\d+\..*)$", body, flags=re.M):
                title = title.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
                out.append(f"\\subsection*{{{title}}}")
        elif body.strip():
            out += [r"\begin{lstlisting}", body.strip("\n"), r"\end{lstlisting}"]
out = [l for i, l in enumerate(out)                      # drop section titles with no code under them
       if not (l.startswith(r"\subsection*") and (i + 1 == len(out) or out[i + 1].startswith(r"\subsection*")))]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"{OUT.name}: {sum(l == chr(92) + 'begin{lstlisting}' for l in out)} code cells")
