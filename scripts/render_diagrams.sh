#!/usr/bin/env bash
# Render every SVG in docs/diagrams to PNG, PDF and JPEG with headless Chrome.
set -euo pipefail
cd "$(dirname "$0")/../docs/diagrams"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
for svg in *.svg; do
  name="${svg%.svg}"
  read -r width height < <(sed -nE 's/.*viewBox="0 0 ([0-9]+) ([0-9]+)".*/\1 \2/p' "$svg" | head -1)
  page="$(mktemp -t "$name").html"
  printf '<!doctype html><meta charset="utf-8"><style>@page{size:%spx %spx;margin:0}html,body{margin:0;background:#fff}img{display:block;width:%spx;height:%spx}</style><img src="file://%s/%s">' \
    "$width" "$height" "$width" "$height" "$PWD" "$svg" > "$page"
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size="$width,$height" --screenshot="$PWD/$name.png" "file://$page" 2>/dev/null
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/$name.pdf" "file://$page" 2>/dev/null
  sips -s format jpeg -s formatOptions 92 "$name.png" --out "$name.jpg" >/dev/null
  rm -f "$page"
  echo "rendered $name (png, pdf, jpg)"
done
