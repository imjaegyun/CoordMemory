#!/usr/bin/env bash
set -euo pipefail

cd /data/home/ijg2603/project/sera

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export MASTER_PORT="${MASTER_PORT:-30217}"
export PYTHONPATH="/data/home/ijg2603/project/sera/other/coord_latent_memory_v1:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-/data/home/ijg2603/miniconda3/envs/cuda124/bin/python}"
OUT_DIR="${OUT_DIR:-other/coord_latent_memory_v1/outputs/full_viscot_qwen25_7b_lora}"

"${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --master_port "${MASTER_PORT}" \
  other/coord_latent_memory_v1/train.py \
  --model_name_or_path "${MODEL_NAME_OR_PATH:-/data/home/ijg2603/data/models/Qwen2.5-VL-7B-Instruct}" \
  --viscot_root "${VISCOT_ROOT:-/data/home/ijg2603/data/datasets/cev_viscot/visual_cot}" \
  --sources "${SOURCES:-gqa,vsr,openimages,visual7w,cub,flickr30k}" \
  --output_dir "${OUT_DIR}" \
  --epochs "${EPOCHS:-1.0}" \
  --max_steps "${MAX_STEPS:-0}" \
  --max_samples_per_source "${MAX_SAMPLES_PER_SOURCE:-0}" \
  --batch_size "${BATCH_SIZE:-1}" \
  --grad_accum_steps "${GRAD_ACCUM_STEPS:-8}" \
  --learning_rate "${LEARNING_RATE:-2e-5}" \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --save_steps "${SAVE_STEPS:-0}" \
  --max_pixels "${MAX_PIXELS:-602112}" \
  --lora_r "${LORA_R:-16}" \
  --lora_alpha "${LORA_ALPHA:-32}" \
  --bbox_loss_weight "${BBOX_LOSS_WEIGHT:-1.0}" \
  --giou_weight "${GIOU_WEIGHT:-2.0}" \
  --answer_loss_weight "${ANSWER_LOSS_WEIGHT:-1.0}"
