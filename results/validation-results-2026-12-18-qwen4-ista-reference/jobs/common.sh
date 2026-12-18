# Shared settings for this folder's jobs. Source it from a job.
# The 2026-12-10 study's environment (llama.cpp build and venv) is reused read-only through its env.sh.
ME=${ME:-/scratch/$USER/qwen4-ista-ref}   # this study; env.sh below sets WORK to the quant study
QUANT=${QUANT:-/scratch/$USER/qwen4-quant}          # llama.cpp 845648f8 + patches, venv (torch, gguf-py)
MLX=${MLX:-/scratch/$USER/qwen4-port/models/qwen4-unsloth-mlx4}   # unsloth/Qwen4-35B-A3B-MLX-4bit (content = f8a5065)
ISTA_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
ISTA_REV=44ffdcf79f095f919c39039aec829d7591813fe9
ISTA1=${ISTA1:-$QUANT/models/baselines/ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
ISTA1_SHA256=6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033
NGRAM=$ME/dl/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
NGRAM_SHA256=537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
# llama.cpp finds split 2 by name: a folder with split 1 and split 2 linked under the build's names
MODEL_DIR=$ME/model
source "$QUANT/jobs/env.sh"
banner
