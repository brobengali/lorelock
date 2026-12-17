"""Publish weights, GGUF quants, eval dataset, and Model Card to Hugging Face Hub & Kaggle."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent


def publish_to_huggingface(
    repo_id: str,
    weights_dir: Optional[Path],
    gguf_path: Optional[Path],
    eval_path: Path,
    model_card_path: Path,
    dry_run: bool = False,
) -> None:
    if dry_run:
        print(f"[DRY RUN] Would upload to Hugging Face Hub repo: {repo_id}")
        print(f"  - Model Card: {model_card_path} -> README.md")
        print(f"  - Eval Dataset: {eval_path} -> data/frozen_npc_eval.jsonl")
        if weights_dir:
            print(f"  - Weights Dir: {weights_dir}")
        if gguf_path:
            print(f"  - GGUF Quant: {gguf_path}")
        return

    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required to publish. Run: pip install huggingface_hub") from exc

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(model_card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(eval_path),
        path_in_repo="data/frozen_npc_eval.jsonl",
        repo_id=repo_id,
        repo_type="model",
    )
    if weights_dir and weights_dir.exists():
        api.upload_folder(
            folder_path=str(weights_dir),
            path_in_repo="weights",
            repo_id=repo_id,
            repo_type="model",
        )
    if gguf_path and gguf_path.exists():
        api.upload_file(
            path_or_fileobj=str(gguf_path),
            path_in_repo=gguf_path.name,
            repo_id=repo_id,
            repo_type="model",
        )
    print(f"Published successfully to https://huggingface.co/{repo_id}")


def publish_to_kaggle(
    kaggle_dataset_slug: str,
    staging_dir: Path,
    weights_dir: Optional[Path],
    gguf_path: Optional[Path],
    eval_path: Path,
    model_card_path: Path,
    dry_run: bool = False,
) -> None:
    metadata = {
        "title": "Lore-Locked Game NPC Dialogue Model (Ashfall)",
        "id": kaggle_dataset_slug,
        "licenses": [{"name": "apache-2.0"}],
    }
    if dry_run:
        print(f"[DRY RUN] Would publish Kaggle package '{kaggle_dataset_slug}' from {staging_dir}")
        return

    import json
    import shutil

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("kaggle is required to publish. Run: pip install kaggle") from exc

    staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_card_path, staging_dir / "README.md")
    shutil.copy2(eval_path, staging_dir / "frozen_npc_eval.jsonl")
    if weights_dir and weights_dir.exists():
        shutil.copytree(weights_dir, staging_dir / "weights", dirs_exist_ok=True)
    if gguf_path and gguf_path.exists():
        shutil.copy2(gguf_path, staging_dir / gguf_path.name)
    (staging_dir / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    api = KaggleApi()
    api.authenticate()
    try:
        api.dataset_create_version(
            folder=str(staging_dir),
            version_notes="Release Lore-Locked NPC weights, GGUF quant, and frozen eval set.",
            dir_mode="zip",
        )
    except Exception:
        api.dataset_create_new(
            folder=str(staging_dir),
            dir_mode="zip",
        )
    print(f"Published successfully to Kaggle: {kaggle_dataset_slug}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish Lore-Locked NPC artifacts to Hugging Face and Kaggle.")
    parser.add_argument("--hf_repo", type=str, default=None, help="Hugging Face repo ID (e.g. username/lore-locked-npc-4b)")
    parser.add_argument("--kaggle_slug", type=str, default=None, help="Kaggle dataset/model slug (e.g. username/lore-locked-npc)")
    parser.add_argument("--weights_dir", type=Path, default=None, help="Directory with .safetensors weights")
    parser.add_argument("--gguf_path", type=Path, default=None, help="Path to Q4_K_M .gguf file")
    parser.add_argument("--eval_path", type=Path, default=ROOT_DIR / "data" / "frozen_npc_eval.jsonl")
    parser.add_argument("--model_card", type=Path, default=ROOT_DIR / "release" / "MODEL_CARD_TEMPLATE.md")
    parser.add_argument("--staging_dir", type=Path, default=ROOT_DIR / "release" / "kaggle_staging")
    parser.add_argument("--dry_run", action="store_true", help="Print upload plan without making network calls")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.hf_repo and not args.kaggle_slug:
        raise SystemExit("Provide at least one of --hf_repo or --kaggle_slug.")

    if args.hf_repo:
        publish_to_huggingface(
            repo_id=args.hf_repo,
            weights_dir=args.weights_dir,
            gguf_path=args.gguf_path,
            eval_path=args.eval_path,
            model_card_path=args.model_card,
            dry_run=args.dry_run,
        )
    if args.kaggle_slug:
        publish_to_kaggle(
            kaggle_dataset_slug=args.kaggle_slug,
            staging_dir=args.staging_dir,
            weights_dir=args.weights_dir,
            gguf_path=args.gguf_path,
            eval_path=args.eval_path,
            model_card_path=args.model_card,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
