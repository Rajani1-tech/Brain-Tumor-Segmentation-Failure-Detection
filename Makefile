CFG ?= configs/default.yaml configs/unet3d.yaml
.PHONY: setup test validate split train eval uncertainty failure nnunet-prep

setup:      ## install package in editable mode
	pip install -e ".[dev]"
test:
	pytest -q
validate:   ## check every patient (files, geometry, labels)
	python scripts/00_validate_data.py -c $(CFG)
split:      ## create frozen patient-level splits
	python scripts/01_make_splits.py -c $(CFG)
train:
	python scripts/03_train.py -c $(CFG)
eval:
	python scripts/04_evaluate.py -c $(CFG) --split test
uncertainty:
	python scripts/05_extract_uncertainty.py -c $(CFG)
failure:
	python scripts/06_failure_detection.py -c $(CFG)
nnunet-prep:
	python scripts/nnunet_prepare.py -c $(CFG)
