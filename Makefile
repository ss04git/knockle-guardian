# ==== Knockle Guardian Makefile ====

# ---- Data ----
.PHONY: data-dummy data-pan12
data-dummy:
	python scripts/make_dummy_data.py

data-pan12:
	python scripts/pan12_prepare.py --input_dir data/raw/PAN12 --output_path data/processed/pan12_turns.parquet

# ---- Train ----
.PHONY: train-text
train-text:
	python -m src.text.train_text_model --train_path data/processed/pan12_turns.parquet \
	  --model_name distilbert-base-uncased --output_dir models/checkpoints/text_base --epochs 2 --bsz 16

# ---- Serve ----
.PHONY: serve-text
serve-text:
	export KG_MODEL_PATH=models/checkpoints/text_base && uvicorn api.app:app --host 0.0.0.0 --port 8080 --reload

# ---- Tests ----
.PHONY: smoke
smoke:
	bash tests/smoke_test.sh

# ---- Docker ----
.PHONY: docker-build-text docker-up-text docker-down
docker-build-text:
	docker build -f infra/docker/Dockerfile.text -t kg-api-text:latest .

docker-up-text:
	docker compose up -d api-text

docker-down:
	docker compose down --remove-orphans
