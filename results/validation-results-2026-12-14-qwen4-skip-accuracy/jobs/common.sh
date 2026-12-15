# Shared by smoke.job and arm.job. WORK holds venv/ (Python 3.12, torch 2.11
# CUDA 12.8, lm-eval 0.4.13, datasets 5.1.0), tf/ (a transformers build with
# Qwen4, 5.27.0.dev0, first on the path), models/, hf/ (the datasets cache),
# jobs/, guess.bin, phone-logs/, prompts/ and expected.tsv. No container: the
# cluster's container runtime stopped running unprivileged on 2026-12-15.
M=$WORK/models/qwen4-app-experts-bf16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=$WORK/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 XDG_CACHE_HOME=$WORK/cache
export PYTHONPATH=$WORK/tf:$WORK/jobs PYTHONNOUSERSITE=1
export EXPECTED_TSV=$WORK/expected.tsv
py() { "$WORK/venv/bin/python" "$@"; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
