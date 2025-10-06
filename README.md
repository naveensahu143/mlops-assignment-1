# ML-Ops Assignment 1

## Overview
This repository contains two training pipelines for the Boston housing dataset:
- Decision Tree regressor (dtree branch)
- Kernel Ridge regressor (kernelridge branch)

Both scripts reuse `src/misc.py` for data loading, preprocessing, training, evaluation, and model saving.

## How to run locally

```bash
python -m venv .venv
source .venv/bin/activate    # on Windows use `.venv\Scripts\activate`
pip install -r requirements.txt

# Run DecisionTree
python dtree/train.py

# Run KernelRidge
python kernelridge/train2.py
```

## Branches required for assignment
- dtree — contains dtree/train.py
- kernelridge — contains kernelridge/train2.py
- main — README + report + workflow
