"""Inspect the generated PDFs directly, page by page, with PyMuPDF.

Checks performed on the actual rendered file (not an HTML preview):

  * page count and per-page text volume
  * blank or near-blank pages
  * text outside the page box (clipping)
  * overlapping text blocks
  * font sizes below the legibility floor
  * embedded fonts
  * every hyperlink, internal and external, with its target
  * rasterisation of every page to .audit/pdf/*.png for visual review

Exit code is non-zero if a hard failure is found, so it can gate a release.

Usage:  npm run pdf:inspect
        python scripts/inspect-pdfs.py

Requires PyMuPDF (import name `pymupdf` in 1.24+, `fitz` in older releases).
Declared in scripts/requirements.txt; install with:
    python -m pip install -r scripts/requirements.txt
"""

import glob
import os
import sys

try:  # PyMuPDF >= 1.24 exposes both names; prefer the canonical one.
    import pymupdf as fitz
    _PYMUPDF_IMPORT = "pymupdf"
except ImportError:  # pragma: no cover - older PyMuPDF only ships `fitz`
    try:
        import fitz
        _PYMUPDF_IMPORT = "fitz"
    except ImportError:
        print(
            "PyMuPDF is required to inspect the generated PDFs.\n"
            "  python -m pip install -r scripts/requirements.txt\n",
            file=sys.stderr,
        )
        raise SystemExit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, ".audit", "pdf")
DPI = 110
MIN_FONT_PT = 6.0

DOCS = [
    ("resume.pdf", "CV"),
    ("resume-ats.pdf", "ATS"),
    ("engineering-portfolio.pdf", "PORTFOLIO"),
]


def rect_area(r):
    return max(0.0, r.width) * max(0.0, r.height)


def intersect(a, b):
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def inspect(path, label):
    doc = fitz.open(path)
    problems = []
    warnings = []
    pages = []

    for pno, page in enumerate(doc, start=1):
        rect = page.rect
        text = page.get_text("text")
        words = len(text.split())

        # blank page
        drawings = page.get_drawings()
        if words == 0 and not drawings:
            problems.append(f"p{pno}: blank page")
        elif words < 25:
            warnings.append(f"p{pno}: only {words} words")

        # text outside the page box
        for block in page.get_text("blocks"):
            x0, y0, x1, y1 = block[:4]
            if x0 < -1 or y0 < -1 or x1 > rect.width + 1 or y1 > rect.height + 1:
                problems.append(
                    f"p{pno}: text block outside page box ({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})"
                )

        # overlapping text blocks
        blocks = [b for b in page.get_text("blocks") if b[4].strip()]
        for i in range(len(blocks)):
            for j in range(i + 1, len(blocks)):
                a = fitz.Rect(blocks[i][:4])
                b = fitz.Rect(blocks[j][:4])
                ov = intersect(a, b)
                if ov > 0.30 * min(rect_area(a), rect_area(b)):
                    problems.append(f"p{pno}: overlapping blocks '{blocks[i][4][:28].strip()}' / '{blocks[j][4][:28].strip()}'")

        # tiny text
        tiny = set()
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    if s["size"] < MIN_FONT_PT and s["text"].strip():
                        tiny.add(round(s["size"], 1))
        if tiny:
            warnings.append(f"p{pno}: text smaller than {MIN_FONT_PT}pt {sorted(tiny)}")

        # fonts
        fonts = {f[3]: f[1] for f in page.get_fonts(full=True)}
        non_embedded = [n for n, t in fonts.items() if t in ("Type3", "n/a")]

        # links
        links = page.get_links()
        ext = [l["uri"] for l in links if l.get("kind") == fitz.LINK_URI]
        internal = [l for l in links if l.get("kind") == fitz.LINK_GOTO]

        # rasterise
        pix = page.get_pixmap(dpi=DPI)
        out_png = os.path.join(OUT, f"{label.lower()}-p{pno:02d}.png")
        pix.save(out_png)

        # ink coverage sanity: a page that rendered nothing is suspicious
        sample = pix.samples
        nonwhite = sum(1 for i in range(0, len(sample), 997) if sample[i] < 250)
        sampled = len(range(0, len(sample), 997))
        coverage = nonwhite / max(1, sampled)

        pages.append(
            {
                "page": pno,
                "words": words,
                "coverage": coverage,
                "links_ext": ext,
                "links_int": len(internal),
                "fonts": fonts,
                "non_embedded": non_embedded,
                "size": (round(rect.width, 1), round(rect.height, 1)),
            }
        )

    doc.close()
    return pages, problems, warnings


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.png")):
        os.remove(f)

    hard_fail = False
    summary = []

    for filename, label in DOCS:
        path = os.path.join(ROOT, "public", filename)
        if not os.path.exists(path):
            print(f"MISSING {filename}")
            hard_fail = True
            continue

        pages, problems, warnings = inspect(path, label)
        uris = sorted({u for p in pages for u in p["links_ext"]})
        internal = sum(p["links_int"] for p in pages)
        embedded = all(not p["non_embedded"] for p in pages)

        print(f"\n=== {filename} ({len(pages)} pages) ===")
        for p in pages:
            print(
                f"  p{p['page']:02d}  words={p['words']:4d}  ink={p['coverage']:.3f}"
                f"  links={len(p['links_ext'])}+{p['links_int']}int  size={p['size']}"
            )
        print(f"  embedded fonts: {'yes' if embedded else 'NO'}")
        print(f"  unique external links: {len(uris)}")
        for u in uris:
            print(f"    - {u}")
        if internal:
            print(f"  internal links: {internal}")
        for w in warnings:
            print(f"  WARN  {w}")
        for pr in problems:
            print(f"  FAIL  {pr}")
            hard_fail = True

        summary.append((filename, len(pages), len(uris), internal, embedded))

    print("\n=== summary ===")
    for s in summary:
        print(f"  {s[0]}: {s[1]} pages, {s[2]} external links, {s[3]} internal, fonts embedded={s[4]}")
    print(f"\nrasterised pages: {len(glob.glob(os.path.join(OUT, '*.png')))} -> {OUT}")

    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()
