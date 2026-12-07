#!/bin/sh
# Generate (and optionally upload) the SHA256SUMS release asset.
#   ./scripts/checksums.sh [version] [--upload]
set -eu
ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
if [ "$#" -ge 1 ] && [ "${1#-}" = "$1" ]; then
  VERSION=$1
  shift
else
  VERSION=$(sed -n 's/^torch\.VERSION = "\(.*\)"$/\1/p' lua/torch/init.lua)
fi
ROCKSPEC="luatorch-${VERSION}-1.rockspec"
[ -f "$ROCKSPEC" ] || { echo "missing $ROCKSPEC" >&2; exit 1; }
sha256sum "$ROCKSPEC" > SHA256SUMS
cat SHA256SUMS
if [ "${1:-}" = "--upload" ]; then
  gh release upload "v${VERSION}" SHA256SUMS --clobber
fi
