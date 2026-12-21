#!/bin/sh
# Download the V-JEPA 2 ViT-L checkpoint (1.3 GB, MIT licence, Meta FAIR)
# into tmp/weights/. Nothing here is committed.
set -eu
cd "$(dirname "$0")/.."
mkdir -p tmp/weights
out=tmp/weights/vjepa2-vitl-fpc64-256.safetensors
[ -f "$out" ] || curl -fL -o "$out" \
    https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/resolve/main/model.safetensors
ls -l "$out"
