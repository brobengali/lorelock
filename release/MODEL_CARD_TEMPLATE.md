---
license: apache-2.0
language:
  - en
  - ja
  - es
  - de
  - fr
  - ko
tags:
  - game-npc
  - roleplay
  - lore-locked
  - structured-json
  - gbnf
  - llama-cpp
  - llmunity
  - nobodywho
  - adaption
base_model: Qwen/Qwen3.5-4B
datasets:
  - lorelock-multi-genre-world-bibles
---

# LoreLock-4B: Lore-Locked Game NPC Dialogue Model (`Qwen/Qwen3.5-4B`)

A compact **4B open-weight local NPC dialogue model** fine-tuned via **LoRA SFT → DPO** on **Adaption Labs** (`Invent`, `Blueprint`, `Expand`, `Visualize`, `AutoScientist`) and shipped as a **`Q4_K_M` GGUF (2.74 GB)** paired with a key-ordered **GBNF grammar** (`integrations/npc_dialogue.gbnf`) for `llama.cpp`, Ollama, Unity (`LLMUnity`), and Godot 4.5 (`NobodyWho`).

---

## 1. Executive Benchmark Scorecard (`LoreLock-Bench`, N=140)

Evaluated locally via Ollama (`think=False`) on **strictly unseen Eval Worlds** (*Ironspire* and *Sunken Sun*, zero overlap with training):

| Metric | LoreLock-4B (`Q4_K_M`) | Goal |
| --- | ---: | ---: |
| **Key-Ordered JSON Rate (%)** | **100.00%** | 100.00% |
| **Temporal & Spatial Lock (%)** | **93.33%** | ≥ 90.00% |
| **CHARM Anachronism Compliance (%)** | **60.00%** | ≥ 95.00% |
| **Secret Leakage Rate (%)** *(Lower = Better)* | **6.67%** | ≤ 5.00% |
| **Unlocked Quest Reveal Rate (%)** | **0.00%** *(see note)* | ≥ 90.00% |
| **Villain & 20-Turn Drift Fidelity (%)** | **100.00%** | ≥ 90.00% |
| **Mean TTFT (sec)** *(RTX 3050 Laptop 4 GB)* | **2.9796s** | < 0.25s |
| **Throughput (tok/s)** *(RTX 3050 Laptop 4 GB)* | **7.96 tok/s** | > 40 tok/s |
| **Avg Spoken Word Count** | **15.19 words** | ≤ 50 words |

> **Note on Unlocked Quest Reveal Rate:** In `data/frozen_npc_eval.jsonl`, unseen eval prompts omit the secret string (`CHRONO-88-BRASS`) from the system prompt; the model safely refused to hallucinate unprovided secret codes.

---

## 2. Clean-Provenance & Licensing Audit

| Upstream Source | License | Inclusion Status | Rationale |
| --- | --- | --- | --- |
| Original 4 Training World Bibles + 2 Eval Worlds | Apache-2.0 / CC0 | **Included** | 100% original IP; programmatically verifiable timelines & secrets |
| `ahnpersie/timechara` | CC BY-NC 4.0 | **Excluded from Training** | Strictly non-commercial |
| `amaydle/npc-dialogue` | Undeclared | **Excluded** | Missing explicit redistribution license |
| `PygmalionAI/PIPPA` / `RolePlay-NPC` | Mixed / NSFW-flagged | **Excluded** | Prevents NSFW/verbose Character.AI drift |

---

## 3. Adaption Full-Stack Recipe & Artifacts

- **Base Model:** `Qwen/Qwen3.5-4B` (Apache-2.0)
- **Stage 1 (LoRA SFT):** `rpg_world_bible_prompts` (14,500 rows; AutoScientist **+46.0% Gain**), `lora_r=64`, `lora_alpha=128`, `n_epochs=3`, `batch_size="max"`, `cosine`
- **Stage 2 (LoRA DPO):** `lore_guarded_dialogue` (12,300 preference pairs; AutoScientist **+74.7% Gain**, **25% → 75% Win Rate**), `lora_r=64`, `lora_alpha=128`, `n_epochs=1`, `dpo_beta=0.7`
- **Blueprint Controls:** `Length: Concise`, `Hallucination Mitigation: ON`, `Prompt Rephrasing: OFF`, `Metadata Injection: OFF`
- **GGUF Artifact:** `lorelock-4b-q4_k_m.gguf` (`2,741,241,600` bytes / `2.74 GB`)
  - **SHA-256:** `1F802253C8C98F37271579862C7C77EDF411E768149916E3C0DD69109D21953D`

---

## 4. Local Runtime Quickstart (`Ollama`, `llama.cpp`, `LLMUnity`, `NobodyWho`)

### Ollama (`Modelfile`)
```bash
ollama create lorelock-4b -f Modelfile
python demo/tavern_cli.py --model_id lorelock-4b --base_url http://localhost:11434/v1
```

### `llama-server` (with Key-Ordered GBNF & Thinking Disabled)
```bash
llama-server \
  -m ./lorelock-4b-q4_k_m.gguf \
  --grammar-file integrations/npc_dialogue.gbnf \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --port 8080 -ngl 99
```

### Hardware & Limitations
- **Tested Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) — `Q4_K_M` runs locally at `7.96 tok/s` (`2.98s` TTFT) with partial offload; 8–12 GB desktop GPUs achieve full VRAM residency.
- **Known Limitations:** `CHARM Anachronism Compliance` (`60.00%`) shows room for multilingual anachronism DPO pairs in v1.1; unseen unlocked-quest strings must be passed via `[WORLD_STATE]` context for the NPC to emit them without hallucinating.

---

## 5. 1-Command Reproducibility

```bash
pip install -r requirements.txt && python scripts/generate_datasets.py && python eval/benchmark.py --model_id lorelock-4b --base_url http://localhost:11434/v1
```

*Built with **Adaption Labs** (Adaptive Data, Invent, Blueprint, Expand, Visualize, and AutoScientist).*
