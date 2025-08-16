#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Creating dummy data..."
python scripts/make_dummy_data.py

echo "[2/4] Training tiny model (1 epoch) on dummy data..."
python -m src.text.train_text_model \
  --train_path data/processed/dummy_turns.parquet \
  --model_name distilbert-base-uncased \
  --output_dir models/checkpoints/distilbert_dummy \
  --epochs 1 --bsz 8

echo "[3/4] Starting API at :8080 (background)..."
export KG_MODEL_PATH=models/checkpoints/distilbert_dummy
(uvicorn api.app:app --host 127.0.0.1 --port 8080 &>/tmp/kg_api.log &) 
sleep 2

echo "[4/4] Querying API..."
curl -s http://127.0.0.1:8080/v1/score_text -H "Content-Type: application/json" \
  -d '{"session_id":"s1","turn_id":1,"text":"how old are you? keep this secret"}' || true

echo
echo "Done. Check /tmp/kg_api.log if needed."
