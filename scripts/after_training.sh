#!/bin/bash
cd ~/Desktop/college_project/brain-tumor-vlm && source .venv/bin/activate
while pgrep -f "python scripts/03_train.py" >/dev/null; do sleep 60; done
powerprofilesctl set performance
C="-c configs/default.yaml configs/unet3d.yaml"
python scripts/04_evaluate.py $C --split val
python scripts/05_extract_uncertainty.py $C --splits val detect test
python scripts/dev_cv.py 0.85
python scripts/dev_cv.py 0.90
echo "ALL DONE"
