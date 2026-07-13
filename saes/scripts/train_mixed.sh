#!/bin/bash
set -e

if [[ -n "${CONDA_PREFIX:-}" ]] && [[ -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON="${CONDA_PREFIX}/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "Python interpreter not found: $PYTHON" >&2
    exit 1
fi

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/train_dual_sae.py"
TARGET_MODEL="${1:-qwen3.5-9b}"
DEVICE="${2:-cuda:0}"

case "$TARGET_MODEL" in
    qwen3.5-9b)
        LAYERS=(27 31)
        ;;
    llama-3.1-8b-instruct)
        LAYERS=(27 31)
        ;;
    ministral)
        LAYERS=(29 33)
        ;;
    *)
        echo "Unknown target model: $TARGET_MODEL" >&2
        echo "Choices: qwen3.5-9b | llama-3.1-8b-instruct | ministral" >&2
        exit 1
        ;;
esac

for LAYER in "${LAYERS[@]}"; do
    echo "========================================"
    echo "Training layer ${LAYER}"
    echo "========================================"
    $PYTHON $SCRIPT \
        --mode dual \
        --target_model "$TARGET_MODEL" \
        --layer $LAYER \
        --target_l0 64 \
        --dict_size 65536 \
        --num_tokens 500000000 \
        --device "$DEVICE"
done

echo "All layers done."
