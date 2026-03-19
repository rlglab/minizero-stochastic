#!/usr/bin/env bash

# Query each GPU’s index and memory used (in MiB), no headers/units
# Output format: "<index>, <memory_used>"
gpu_info=$(nvidia-smi \
    --query-gpu=index,memory.used \
    --format=csv,noheader,nounits)

# Find the line with the smallest memory value, then extract its index
most_idle_gpu=$(printf "%s\n" "$gpu_info" \
    | sort -t',' -k2 -n \
    | cut -d',' -f1 \
    | tr -d ' ')

echo "$most_idle_gpu" | head -n${1:-1}
