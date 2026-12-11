#!/bin/sh
set -e

mkdir -p inspect-out
zig build inspect -Doptimize=ReleaseFast -- all > inspect-out/model.txt 2>&1
zig build build-executable disassemble-executable -Doptimize=ReleaseFast \
  > inspect-out/disassembly.txt 2>&1

nm zig-out/bin/zgc-executable > inspect-out/symbols.txt
if command -v otool >/dev/null 2>&1; then
  otool -l zig-out/bin/zgc-executable > inspect-out/load-commands.txt
fi
