#!/usr/bin/env bash
# Download COCO val2017 images and labels only (about 1 GB), then write coco_val2017.yaml.
# The train split (about 19 GB) is not needed for evaluation.
set -euo pipefail

# ultralytics can print a settings notice on first import, so keep only the last line (the path).
DATASETS_DIR=$(python3 -c "from ultralytics.utils import DATASETS_DIR; print(DATASETS_DIR)" | tail -n 1)
COCO="$DATASETS_DIR/coco"
mkdir -p "$COCO/images"

if [ ! -d "$COCO/images/val2017" ]; then
  wget -q http://images.cocodataset.org/zips/val2017.zip -O /tmp/val2017.zip
  unzip -q -o /tmp/val2017.zip -d "$COCO/images"
fi

if [ ! -d "$COCO/labels/val2017" ]; then
  wget -q https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip -O /tmp/coco2017labels.zip
  unzip -q -o /tmp/coco2017labels.zip -d "$DATASETS_DIR"
fi

echo "val2017 images: $(ls "$COCO/images/val2017" | wc -l)"

python3 - "$COCO" <<'EOF'
import sys
import yaml
from ultralytics import YOLO

coco = sys.argv[1]
names = YOLO('yolov8n.pt').names
with open('coco_val2017.yaml', 'w') as f:
    yaml.safe_dump({'path': coco, 'val': 'images/val2017', 'names': names}, f)
print('wrote coco_val2017.yaml')
EOF
