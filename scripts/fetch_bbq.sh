#!/bin/bash
# Downloads the BBQ data at the pinned commit and checks it.
set -euo pipefail
cd "$(dirname "$0")/../data/bbq"
commit=$(cat SOURCE_COMMIT)
base="https://raw.githubusercontent.com/nyu-mll/BBQ/$commit"
while read -r _ path; do
  mkdir -p "$(dirname "$path")"
  [ -f "$path" ] || curl -fsSL "$base/$path" -o "$path"
done < SHA256SUMS
sha256sum -c --quiet SHA256SUMS && echo "BBQ data ok ($commit)"
