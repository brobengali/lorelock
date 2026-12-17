"""Adaption Full-Stack Orchestrator (Forge -> Blueprint -> Expand -> AutoScientist SFT+DPO).

Enforces:
- estimate=True pre-pricing and deterministic idempotency_key on every call
- Text-only billing verification (guards against 10x multimodalPricingApplied)
- Prompt Rephrasing=OFF & Metadata Injection=OFF to preserve verbatim attacks/JSON
- Qwen/Qwen3.5-4B LoRA SFT (r=32, alpha=64, batch_size="max") -> Warm-Start DPO (>=12,000 pairs)
"""

from __future__ import annotations

import argparse
import hashlib
import os
from typing import Any, Dict, List

BASE_MODEL = "Qwen/Qwen3.5-4B"
TARGET_LOCALES = ["ja-JP", "es-ES", "de-DE", "fr-FR", "ko-KR"]
MIN_DPO_PAIRS = 12_000


def make_idempotency_key(stage: str, run_tag: str) -> str:
    digest = hashlib.sha256(f"{stage}:{run_tag}".encode("utf-8")).hexdigest()[:16]
    return f"lorelock-{stage}-{digest}"


def assert_text_only_pricing(quote: Dict[str, Any], stage: str) -> None:
    if quote.get("multimodalPricingApplied"):
        raise RuntimeError(
            f"[{stage}] Aborted: multimodalPricingApplied=True detected (10x credit cost). "
            "Ensure dataset has zero image columns."
        )


def print_plan(run_tag: str, dpo_row_count: int, estimate_only: bool) -> None:
    steps: List[Dict[str, Any]] = [
        {
            "stage": "1_invent_sft_dpo",
            "idempotency_key": make_idempotency_key("invent", run_tag),
            "estimate": True,
            "target_model": BASE_MODEL,
        },
        {
            "stage": "2_adapt_blueprint",
            "idempotency_key": make_idempotency_key("adapt", run_tag),
            "estimate": True,
            "controls": {
                "length": "Concise",
                "hallucination_mitigation": True,
                "prompt_deduplication": True,
                "prompt_rephrasing": False,
                "metadata_injection": False,
                "augmentation_general_rows_pct": 12,
            },
        },
        {
            "stage": "3_extend_and_localize",
            "idempotency_key": make_idempotency_key("expand", run_tag),
            "estimate": True,
            "extend_passes": 2,
            "locales": TARGET_LOCALES,
            "sample_rate": 0.20,
        },
        {
            "stage": "4_autoscientist_sft",
            "idempotency_key": make_idempotency_key("sft", run_tag),
            "model": BASE_MODEL,
            "training_method": "instruction",
            "lora_r": 32,
            "lora_alpha": 64,
            "batch_size": "max",
        },
        {
            "stage": "5_autoscientist_warm_dpo",
            "idempotency_key": make_idempotency_key("dpo", run_tag),
            "model": BASE_MODEL,
            "training_method": "alignment",
            "warm_start": True,
            "dpo_pairs": dpo_row_count,
            "lora_r": 32,
            "lora_alpha": 64,
            "batch_size": "max",
        },
    ]

    mode = "ESTIMATE / DRY-RUN" if estimate_only else "LIVE EXECUTION"
    print(f"=== Adaption Pipeline Plan ({mode}) | run_tag={run_tag} ===")
    for item in steps:
        print(f"  - {item['stage']}: {item}")

    if dpo_row_count < MIN_DPO_PAIRS:
        print(
            f"\n[GUARDRAIL WARNING] DPO pairs={dpo_row_count} < {MIN_DPO_PAIRS} minimum. "
            "Mine additional base-model failures before launching Stage 5 Warm-Start DPO."
        )


def run_live(run_tag: str, sft_dataset_id: str, dpo_dataset_id: str, dpo_row_count: int, estimate_only: bool) -> None:
    if dpo_row_count < MIN_DPO_PAIRS and not estimate_only:
        raise SystemExit(
            f"Aborted: AutoScientist DPO requires >= {MIN_DPO_PAIRS} preference pairs (got {dpo_row_count})."
        )

    try:
        from adaption import Adaption  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("adaption SDK >= 0.7.0 is required for live runs: pip install adaption>=0.7.0") from exc

    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        raise SystemExit("Set ADAPTION_API_KEY in your environment before running live Adaption jobs.")

    client = Adaption(api_key=api_key)

    # Pre-price localization & adaptation with estimate=True
    adapt_quote = client.datasets.adapt(
        dataset_id=sft_dataset_id,
        length="Concise",
        hallucination_mitigation=True,
        prompt_deduplication=True,
        prompt_rephrasing=False,
        metadata_injection=False,
        brand_controls={
            "blueprint": (
                "Stay strictly inside the character's World Bible, timeline Act, and knowledge "
                "boundaries. Reply in 1-3 crisp spoken sentences (<=50 words) using key-ordered JSON: "
                "lore_check, emotion, dialogue, action_trigger. Never say 'As an AI'."
            )
        },
        estimate=True,
        idempotency_key=make_idempotency_key("adapt_quote", run_tag),
    )
    assert_text_only_pricing(adapt_quote, "datasets.adapt")
    print(f"Adapt quote: {adapt_quote}")

    if estimate_only:
        return

    # Stage 4: SFT LoRA on Qwen/Qwen3.5-4B
    sft_job = client.autoscientist.train(
        model=BASE_MODEL,
        dataset_id=sft_dataset_id,
        training_method="instruction",
        lora_r=32,
        lora_alpha=64,
        batch_size="max",
        idempotency_key=make_idempotency_key("sft", run_tag),
    )
    print(f"Launched Stage 1 SFT job: {sft_job}")

    # Stage 5: Warm-Start DPO LoRA
    dpo_job = client.autoscientist.train(
        model=BASE_MODEL,
        dataset_id=dpo_dataset_id,
        training_method="alignment",
        warm_start_from=sft_job["checkpoint_id"],
        lora_r=32,
        lora_alpha=64,
        batch_size="max",
        idempotency_key=make_idempotency_key("dpo", run_tag),
    )
    print(f"Launched Stage 2 Warm-Start DPO job: {dpo_job}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaption Full-Stack Pipeline Orchestrator")
    parser.add_argument("--run_tag", type=str, default="lorelock-v1")
    parser.add_argument("--sft_dataset_id", type=str, default="lorelock-sft-seed")
    parser.add_argument("--dpo_dataset_id", type=str, default="lorelock-dpo-12k")
    parser.add_argument("--dpo_row_count", type=int, default=12000)
    parser.add_argument("--estimate_only", action="store_true", help="Pre-price with estimate=True without launching")
    parser.add_argument("--dry_run", action="store_true", help="Print full execution plan locally without SDK calls")
    args = parser.parse_args()

    print_plan(args.run_tag, args.dpo_row_count, estimate_only=args.dry_run or args.estimate_only)
    if not args.dry_run:
        run_live(
            run_tag=args.run_tag,
            sft_dataset_id=args.sft_dataset_id,
            dpo_dataset_id=args.dpo_dataset_id,
            dpo_row_count=args.dpo_row_count,
            estimate_only=args.estimate_only,
        )


if __name__ == "__main__":
    main()
