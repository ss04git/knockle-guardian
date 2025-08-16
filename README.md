# Knockle Guardian — Clean Restart (Text MVP)

This is a **minimal, self-contained** scaffold to get the text-only grooming detection MVP running fast, with a **dummy dataset** for a smoke test.

## What’s included
- `scripts/make_dummy_data.py` – creates a small synthetic turn-level dataset to verify the pipeline.
- `scripts/pan12_prepare.py` – template to convert PAN12 SPI to the unified schema (turn-level parquet).
- `src/text/train_text_model.py` – fine-tunes a small transformer (default: `distilbert-base-uncased`) with a **lead-time–aware loss**.
- `src/text/infer_service.py` – FastAPI inference API (`/v1/score_text`), model path configurable via env var.
- `eval/metrics.py` – AUROC/AUPR and Average Lead Time (ALT).
- `tests/smoke_test.sh` – one-command smoke test using the dummy data.
- `docs/methods_text.md` – paper-ready text methods paragraph.

## Quickstart

### 1) Environment
```bash
conda create -n knockle python=3.10 -y
conda activate knockle
pip install -r requirements.txt
```

### 2) Run a smoke test (uses dummy data, 1 epoch)
```bash
bash tests/smoke_test.sh
```
This will:
- generate `data/processed/dummy_turns.parquet`
- train a tiny model for 1 epoch to `models/checkpoints/distilbert_dummy`
- start a local FastAPI server at `http://127.0.0.1:8080`
- send a test request

### 3) Train on real PAN12 (replace with your path)
```bash
python scripts/pan12_prepare.py --input_dir data/raw/PAN12 --output_path data/processed/pan12_turns.parquet

python -m src.text.train_text_model   --train_path data/processed/pan12_turns.parquet   --model_name distilbert-base-uncased   --output_dir models/checkpoints/distilbert_pan12   --epochs 2 --bsz 16
```

### 4) Run the API with your checkpoint
```bash
export KG_MODEL_PATH=models/checkpoints/distilbert_pan12
uvicorn api.app:app --host 0.0.0.0 --port 8080 --reload
```

### 5) cURL example
```bash
curl -s http://127.0.0.1:8080/v1/score_text -H "Content-Type: application/json"   -d '{"session_id":"s1","turn_id":1,"text":"how old are you? do not tell your parents"}' | jq
```

## Notes
- DistilBERT keeps VRAM low for fast iteration. Swap to DeBERTa later.
- Lead-time loss weights earlier turns more, encouraging **early detection**.
- Stage labels in PAN12 are weakly inferred here; you can replace or refine with expert labels.
