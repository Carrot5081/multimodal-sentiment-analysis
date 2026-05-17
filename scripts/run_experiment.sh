#!/bin/bash
# Run one config across all 3 seeds and then summarise.
#
# Usage:
#   bash scripts/run_experiment.sh configs/ours_full.yaml
#   bash scripts/run_experiment.sh configs/ours_full.yaml --device cuda:1
#
# To run ALL 5 configs in sequence:
#   for cfg in configs/*.yaml; do bash scripts/run_experiment.sh "$cfg"; done

set -euo pipefail

CONFIG="${1:?Usage: run_experiment.sh <config.yaml> [extra train.py args]}"
shift || true          # remaining args (e.g. --device cuda:1) passed to train.py

for SEED in 1111 2222 3333; do
    echo "======================================================"
    echo " Config : $CONFIG"
    echo " Seed   : $SEED"
    echo "======================================================"
    python src/train.py --config "$CONFIG" --seed "$SEED" "$@"
done

echo ""
echo "=== Training complete. Summarising results ==="
python scripts/summarise_results.py --config "$CONFIG"
