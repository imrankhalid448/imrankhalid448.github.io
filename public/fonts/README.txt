Self-hosted webfonts
====================

Three files, one per family, subset to the glyphs this site actually renders.
Served from this origin instead of fonts.googleapis.com.

  File                     Covers        Size     Licence
  -----------------------  ------------  -------  ------------------------
  instrument-serif.woff2   400           13.0 kB  SIL Open Font License 1.1
  inter-tight.woff2        400–600       31.1 kB  SIL Open Font License 1.1
  jetbrains-mono.woff2     400–500       27.6 kB  SIL Open Font License 1.1

Inter Tight and JetBrains Mono are variable fonts, so a single file with a
weight range covers every weight the design uses. Do not add one file per
weight: Google serves the same variable file for each weight it is asked for,
which is how this directory once held 213 kB for 72 kB of content (the three
Inter Tight files were byte-identical).

Subsetting keeps the glyphs found in dist/, src/ and the root HTML, plus a
conservative base set — printable ASCII, Latin-1 letters, curly quotes, en/em
dashes, bullets, arrows — so punctuation never falls back to another face
mid-sentence. If new copy introduces a character outside that set (a Greek
symbol, CJK, an emoji), re-run the subset step and it will be picked up.

Regenerate
----------
  npm run fonts                  # fetch upstream into .cache/fonts, then subset
  npm run fonts:subset           # re-subset already-downloaded files

Requires fonttools and brotli:  python -m pip install -r scripts/requirements.txt

Licence
-------
All three families are published under the SIL Open Font License, which permits
redistribution and self-hosting, including commercially. The licence requires
that the fonts not be sold on their own and that any derivative not use the
reserved font names.

Upstream sources:
  https://fonts.google.com/specimen/Instrument+Serif
  https://fonts.google.com/specimen/Inter+Tight
  https://fonts.google.com/specimen/JetBrains+Mono

Full licence text: https://openfontlicense.org/open-font-license-official-text/
