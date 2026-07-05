#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=step3/src \
/root/miniconda3/envs/castex/bin/python step3/main.py  \
--config step3/configs/full_pipeline_gsplat.yaml \
--prompt "a woman wearing a silver puffer jacket and black pants" \
--out step3/outputs/demo_puffer_gsplat \
--device cuda:0 \
--no_stage2
