#!/bin/bash
eval "$(conda shell.bash hook)"
conda activate bge
python comprehension.py
conda deactivate