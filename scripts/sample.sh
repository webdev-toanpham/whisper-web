#!/bin/sh
# A Vietnamese recording for the bench, bench/public/sample.wav (16 kHz mono), spoken by
# macOS's Linh voice from scripts/sample.txt. Not committed: it is Apple's voice.
set -e
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
say -v Linh -o "$tmp/sample.aiff" -f scripts/sample.txt
mkdir -p bench/public
afconvert -f WAVE -d LEI16@16000 -c 1 "$tmp/sample.aiff" bench/public/sample.wav
afinfo bench/public/sample.wav | grep -E 'duration|Data format'
