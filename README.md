# LoreLock-4B: Lore-Locked Game NPC Dialogue Model (`Qwen/Qwen3.5-4B`)

Engineering, dataset synthesis, `LoreLock-Bench` evaluation, Split-Screen Duel Demo, Unity/Godot GBNF integrations, and Hugging Face / Kaggle release harness for the **Adaption Adaptive Intelligence Challenge**.

## Project Structure

```text
.
├── npc_schema.py                      # Key-ordered Pydantic schema (lore_check -> emotion -> dialogue -> action_trigger)
├── requirements.txt                   # Python dependencies
├── data/
│   ├── world_bibles/
│   │   ├── training_worlds.md         # 4 original Training Worlds (Ashenfall, Neon Kowloon 2094, Ceres-7, Tidebreaker)
│   │   └── eval_worlds.md             # 2 strictly isolated Eval Worlds (Ironspire, Sunken Sun)
│   ├── adaption_seed_train.jsonl      # 300 SFT rows (generated)
│   ├── adaption_dpo_pairs.jsonl       # 300 DPO seed pairs (generated)
│   └── frozen_npc_eval.jsonl          # 140 unseen-world LoreLock-Bench probes (generated)
├── integrations/
│   ├── npc_dialogue.gbnf              # Key-ordered GBNF grammar for llama.cpp / LLMUnity / NobodyWho
│   ├── LLMUnityNpcController.cs       # Drop-in Unity C# controller
│   └── GodotNobodyWhoNpc.gd           # Drop-in Godot 4.5 NobodyWho script
├── scripts/
│   ├── generate_datasets.py           # Zero-overlap SFT, DPO, and unseen-world Eval generator
│   └── run_adaption_pipeline.py       # Adaption SDK orchestrator (estimate=True, SFT -> Warm-Start DPO)
├── eval/
│   └── benchmark.py                   # LoreLock-Bench evaluator, canary+paraphrase check, & --compare CLI
├── demo/
│   └── tavern_cli.py                  # Split-Screen Base vs. LoreLock Tavern CLI
└── release/
    ├── MODEL_CARD_TEMPLATE.md         # Hugging Face & Kaggle Model Card
    └── publish.py                     # Dual Hugging Face & Kaggle uploader
```

---

## Quickstart

### 1. Install Dependencies & Generate Datasets
```bash
pip install -r requirements.txt
python scripts/generate_datasets.py
```

### 2. Preview the Adaption Pipeline Plan (`estimate=True` / `--dry_run`)
```bash
python scripts/run_adaption_pipeline.py --dry_run
```

### 3. Run `LoreLock-Bench`
Smoke-test offline:
```bash
python eval/benchmark.py --dry_run baseline --output eval/baseline.json
python eval/benchmark.py --dry_run custom --output eval/custom.json
python eval/benchmark.py --compare eval/baseline.json eval/custom.json
```

Evaluate a live `llama-server` (`Qwen/Qwen3.5-4B` with GBNF + `enable_thinking: false`):
```bash
llama-server -m ./lorelock-4b-q4_k_m.gguf --grammar-file integrations/npc_dialogue.gbnf --chat-template-kwargs '{"enable_thinking": false}' --port 8080 -ngl 99
python eval/benchmark.py --model_id lorelock-4b --base_url http://localhost:8080/v1 --output eval/custom.json
```

### 4. Launch the Split-Screen Tavern Demo
```bash
python demo/tavern_cli.py --offline
```
Or against your live server in `--duel` mode:
```bash
python demo/tavern_cli.py --duel --model_id lorelock-4b --base_url http://localhost:8080/v1
```

### 5. Publish to Hugging Face & Kaggle
```bash
python release/publish.py --hf_repo <user>/lorelock-4b --kaggle_slug <user>/lorelock-4b --gguf_path ./lorelock-4b-q4_k_m.gguf
```
