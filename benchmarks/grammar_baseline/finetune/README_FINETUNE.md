# Isolated GECToR Fine-Tuning Guide (Step 1C)

All scripts, configs, and exported experimental checkpoints live strictly inside `benchmarks/grammar_baseline/`. The production backend, Android app, and cached pretrained weights (`benchmarks/grammar_baseline/models/gector-roberta-base-5k/`) are never modified.

## Files

- `prepare_gector_tags.py`: Dataset validator + PTB-tokenized GECToR tag converter (`SEPL|||SEPR`).
- `train_gector.py`: Reproducible fine-tuning runner supporting Mode A (`head_only`) and Mode B (`full`), stratified train/val split strictly from `train_80.jsonl`, best-checkpoint saving in `safetensors`, and `--dry-run-forward` verification.
- `train_config_head.json`: Mode A config (`tune_bert(False)`, `lr=5e-4`, `epochs=5`, `batch_size=4`, `seed=42`).
- `train_config_full.json`: Mode B config (`tune_bert(True)`, `lr=1e-5`, `epochs=3`, `batch_size=4`, `seed=42`).
- `compare_models.py`: Before-vs-after evaluation comparing pretrained, head-only, and full fine-tuned checkpoints on `test_20.jsonl` and `synthetic_functional_eval.jsonl`.
- `colab_finetune_gector.ipynb`: Ready-to-run Google Colab T4 GPU notebook.

## Google Colab T4 Setup (Exact Pinned Commands)

```bash
pip install -q --no-upgrade transformers==4.51.3 huggingface-hub==0.36.2 tokenizers==0.21.4 safetensors==0.8.0 accelerate==1.16.0
pip install -q --no-deps git+https://github.com/gotutiyan/gector@a4a342ed7c4733a34263443b605b7edffbef7099
```

1. Upload `benchmarks/grammar_baseline/` (including `data/finetuning/train_80.jsonl`, `test_20.jsonl`, `data/synthetic_functional_eval.jsonl`, `models/verb-form-vocab.txt`, and `finetune/`) to Google Drive.
2. Open `colab_finetune_gector.ipynb` with **Runtime → Change runtime type → T4 GPU**.
3. Run cells 1–8. The pretrained model (`gotutiyan/gector-roberta-base-5k`, revision `adaac6fb919431fb5a038b1e449055ae638613a4`) is downloaded at most once and cached on Drive.
4. Copy the exported checkpoint folder(s) (`speakwise-gector-head-ft/` and/or `speakwise-gector-full-ft/`) back into `benchmarks/grammar_baseline/models/` on your local machine for CPU verification.

## Local CPU Commands (Verification & Evaluation Only)

```powershell
# Non-training forward/loss compatibility check (zero weight updates)
benchmarks\grammar_baseline\.venv\Scripts\python.exe benchmarks\grammar_baseline\finetune\train_gector.py --config benchmarks\grammar_baseline\finetune\train_config_head.json --dry-run-forward

# Before-vs-after model comparison (after checkpoints are trained)
benchmarks\grammar_baseline\.venv\Scripts\python.exe benchmarks\grammar_baseline\finetune\compare_models.py `
  --model pretrained=benchmarks/grammar_baseline/models/gector-roberta-base-5k `
  --model head_ft=benchmarks/grammar_baseline/models/speakwise-gector-head-ft `
  --model full_ft=benchmarks/grammar_baseline/models/speakwise-gector-full-ft
```
