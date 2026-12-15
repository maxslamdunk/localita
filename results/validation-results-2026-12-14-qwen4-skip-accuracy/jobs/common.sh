# Shared by smoke.job and arm.job. WORK holds containers/, models/, hf/ (the
# datasets cache), pyuser/ (lm-eval), tf/ (a transformers build with Qwen4),
# shim/, jobs/, guess.bin, phone-logs/, prompts/ and expected.tsv.
C=$WORK/containers/vllm-0.32.0-cu129.sif
M=$WORK/models/qwen4-app-experts-bf16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=$WORK/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 XDG_CACHE_HOME=$WORK/cache
# tf/ comes first: the image's transformers predates Qwen4. shim/torchcodec
# stands in for the image's CUDA 13 torchcodec, which cannot load.
export APPTAINERENV_PYTHONPATH=$WORK/tf:$WORK/shim:$WORK/jobs APPTAINERENV_PYTHONUSERBASE=$WORK/pyuser
export APPTAINERENV_EXPECTED_TSV=$WORK/expected.tsv
py() { apptainer exec --nv -B "$WORK" -B "$(readlink -f "$WORK")" "$C" python3 "$@"; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
