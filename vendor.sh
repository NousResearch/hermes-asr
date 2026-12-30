#!/usr/bin/env bash
# Rebuild vendor/tinyasr from the commit in UPSTREAM plus patches/, in order.
set -euo pipefail
cd "$(dirname "$0")"
read -r url sha < UPSTREAM
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git -C "$tmp" init -q
git -C "$tmp" fetch -q --depth 1 "$url" "$sha"
rm -rf vendor/tinyasr; mkdir -p vendor/tinyasr
git -C "$tmp" archive "$sha" Cargo.toml src include README.md LICENSE | tar -x -C vendor/tinyasr
for p in patches/*.patch; do patch -s -d vendor/tinyasr -p1 < "$p"; done
