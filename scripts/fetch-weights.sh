#!/bin/sh
# Download the checkpoints of the large encoders into tmp/weights/. Nothing
# here is committed.
#   fetch-weights.sh        V-JEPA 2 ViT-L (1.3 GB, MIT licence, Meta FAIR)
#   fetch-weights.sh ct-fm  CT-FM feature extractor (311 MB, Apache-2.0,
#                           project-lighter on Hugging Face)
#   fetch-weights.sh 2.1    V-JEPA 2.1 ViT-L, distilled from ViT-G (1.3 GB):
#                           Meta's weights in a safetensors conversion by
#                           apiantonio on Hugging Face; the port is checked
#                           against Meta's own code and checkpoint (see
#                           fixtures/vjepa2.1-vitl-384.reference.txt)
set -eu
cd "$(dirname "$0")/.."
mkdir -p tmp/weights
case "${1:-2}" in
    2) out=tmp/weights/vjepa2-vitl-fpc64-256.safetensors
       url=https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/resolve/main/model.safetensors ;;
    2.1) out=tmp/weights/vjepa2.1-vitl-384.safetensors
       url=https://huggingface.co/apiantonio/vjepa2.1-vit-large-384/resolve/main/model.safetensors ;;
    ct-fm) out=tmp/weights/ct-fm-feature-extractor.safetensors
       url=https://huggingface.co/project-lighter/ct_fm_feature_extractor/resolve/main/model.safetensors ;;
    *) echo "usage: fetch-weights.sh [2|2.1|ct-fm]" >&2; exit 2 ;;
esac
[ -f "$out" ] || curl -fL -o "$out" "$url"
ls -l "$out"
