"""
Build a single, self-contained HTML copy of the write-up.

  ./qenv/bin/python make_html.py            # dark (black background) -> writeup.html
  ./qenv/bin/python make_html.py --light    # light                   -> writeup_light.html

writeup.src.html refers to images as src="figures/NAME.png", so it also opens directly in a
browser from the project folder (light).  The built files have every image embedded (base64), so
they can be moved, mailed or opened offline without the figure folders.  The dark build uses the
dark renderings in figures_dark/ (GROVER_THEME=dark make_figures.py / scaling.py figures).
"""
import base64
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "writeup.src.html")


def inline(match):
    with open(os.path.join(HERE, match.group(1)), "rb") as f:
        return f'src="data:image/png;base64,{base64.b64encode(f.read()).decode("ascii")}"'


if __name__ == "__main__":
    light = "--light" in sys.argv[1:]
    out = os.path.join(HERE, "writeup_light.html" if light else "writeup.html")
    with open(SRC, encoding="utf-8") as f:
        html = f.read()
    if not light:
        html = html.replace('<html lang="en">', '<html lang="en" data-theme="dark">', 1)
        html = html.replace('src="figures/', 'src="figures_dark/')
    pattern = r'src="(figures(?:_dark)?/[^"]+\.png)"'
    missing = [m for m in re.findall(pattern, html) if not os.path.exists(os.path.join(HERE, m))]
    if missing:
        raise SystemExit(f"missing figures (run make_figures.py / scaling.py figures"
                         f"{'' if light else ' with GROVER_THEME=dark'} first): {missing}")
    html, n = re.subn(pattern, inline, html)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"saved {out}  ({'light' if light else 'dark'}, {n} images embedded, "
          f"{os.path.getsize(out) / 1e6:.1f} MB)")
