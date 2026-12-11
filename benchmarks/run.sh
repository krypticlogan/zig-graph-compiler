#!/bin/bash
set -e
results="benchmarks/results-$(date +%F).json"
zig build check-workloads -Doptimize=ReleaseFast -Dout="$results"
zig build benchmark-suite -Doptimize=ReleaseFast -Dout="$results"
