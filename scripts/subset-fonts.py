#!/usr/bin/env python3
"""Subset the self-hosted fonts to the characters this site actually renders.

Why this exists
---------------
`scripts/fetch-fonts.mjs` downloads the full Google Fonts variable files. The
first version of the self-hosting work shipped them untouched, and shipped the
same variable file three times (once per declared weight) because the downloader
named each file after the weight it was requested for. That cost 213 kB for
121 kB of byte-identical duplicates.

This script fixes both problems:

1. One file per family, because Inter Tight and JetBrains Mono are variable
   fonts with a `wght` axis. Declaring `font-weight: 400 600` on a single
   `@font-face` is what the variable format is for.
2. The glyph set is cut down to characters that exist in the built output,
   collected from dist/ plus a conservative base set (Latin-1 letters,
   typographic quotes and dashes, arrows, bullets) so that punctuation never
   falls back to a different face mid-sentence.

Instrument Serif is static, so it is simply subset.

Usage:  npm run fonts            (fetch-fonts.mjs then this)
        python scripts/subset-fonts.py   (subset already-downloaded files)
Requires: fonttools, brotli  (see scripts/requirements.txt)
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Upstream downloads from scripts/fetch-fonts.mjs. Kept out of public/ because
# they are inputs, not assets.
SRC = ROOT / ".cache" / "fonts"
DIST = ROOT / "dist"

# family -> (input file, output file, expected weight axis range or None)
FAMILIES = {
    "instrument-serif": ("instrument-serif-400.woff2", "instrument-serif.woff2", None),
    "inter-tight": ("inter-tight-400.woff2", "inter-tight.woff2", (400, 600)),
    "jetbrains-mono": ("jetbrains-mono-400.woff2", "jetbrains-mono.woff2", (400, 500)),
}

# Always keep these, whatever the current copy happens to say. Losing an
# en-dash or a right single quote to a subset is invisible until a sentence
# renders in the fallback face.
BASE = set(range(0x20, 0x7F))                      # printable ASCII
BASE |= set(range(0xA0, 0x100))                    # Latin-1 letters, °, ·, ×
BASE |= {
    0x2013, 0x2014,                                # en dash, em dash
    0x2018, 0x2019, 0x201A, 0x201C, 0x201D, 0x201E,  # curly quotes
    0x2022, 0x2026, 0x2039, 0x203A,                # bullet, ellipsis, guillemets
    0x2192, 0x2190, 0x2191, 0x2193,                # arrows
    0x2713, 0x2717, 0x00B7, 0x2261, 0x2260, 0x2264, 0x2265,
}


def collect_codepoints() -> set[int]:
    """Characters present in the built site, plus the safe base set."""
    found: set[int] = set(BASE)
    if DIST.exists():
        for pattern in ("**/*.html", "**/*.css", "**/*.js", "**/*.svg", "**/*.xml"):
            for path in DIST.glob(pattern):
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                found |= {ord(ch) for ch in text if ord(ch) > 0x7F}
    # Source files can contain copy that the build moves around.
    for pattern in ("*.html", "src/*.js", "src/*.css"):
        for path in ROOT.glob(pattern):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            found |= {ord(ch) for ch in text if ord(ch) > 0x7F}
    # Drop control characters and anything above the BMP planes we do not use.
    return {cp for cp in found if 0x20 <= cp <= 0xFFFF}


def subset(src: Path, dst: Path, codepoints: set[int]) -> tuple[int, int]:
    before = src.stat().st_size
    unicodes = ",".join(f"U+{cp:04X}" for cp in sorted(codepoints))
    cmd = [
        sys.executable, "-m", "fontTools.subset", str(src),
        f"--unicodes={unicodes}",
        "--layout-features=kern,liga,calt,case,tnum,ccmp,mark,mkmk",
        "--flavor=woff2",
        "--no-hinting",
        "--desubroutinize",
        "--recalc-bounds",
        f"--output-file={dst}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"pyftsubset failed for {src.name}")
    return before, dst.stat().st_size


def main() -> int:
    codepoints = collect_codepoints()
    print(f"keeping {len(codepoints)} codepoints\n")

    total_before = total_after = 0
    rows = []
    DST = ROOT / "public" / "fonts"
    DST.mkdir(parents=True, exist_ok=True)
    for family, (src_name, dst_name, weights) in FAMILIES.items():
        src = SRC / src_name
        if not src.exists():
            print(f"  MISSING .cache/fonts/{src_name} — run node scripts/fetch-fonts.mjs first",
                  file=sys.stderr)
            return 1
        dst = DST / dst_name
        before, after = subset(src, dst, codepoints)
        total_before += before
        total_after += after
        rows.append((family, weights, before, after))

    for family, weights, before, after in rows:
        rng = f"{weights[0]}–{weights[1]}" if weights else "400"
        saved = 100 * (1 - after / before)
        print(f"  {family:<18} wght {rng:<9} {before/1024:6.1f} kB -> {after/1024:6.1f} kB  (-{saved:.0f}%)")

    print(f"\n  {'total':<18} {'':<14} {total_before/1024:6.1f} kB -> {total_after/1024:6.1f} kB "
          f"(-{100*(1-total_after/total_before):.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
