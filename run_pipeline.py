"""Master automation pipeline for IndicRAG-QA."""
import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from indicrag.common import ART, C, PROC, RES, dump, load, read_jsonl
from indicrag.llm import check_gpu_compatibility

LOG_PATH = RES / "pipeline.log"
STATE_PATH = RES / "pipeline_state.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("indicrag.pipeline")


def save_state(state: dict) -> None:
    dump(STATE_PATH, state)


def run_smoke_tests() -> dict:
    log.info("Running lightweight smoke tests (pytest)...")
    res = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        log.error("Smoke tests failed:\n%s\n%s", res.stdout, res.stderr)
        raise RuntimeError("Smoke tests failed; stopping dependent stages.")
    log.info("Smoke tests passed: %s", res.stdout.strip())
    gpu_report = {k: check_gpu_compatibility(k) for k in C["llms"]}
    for k, info in gpu_report.items():
        status = "OK" if info["compatible"] else f"INCOMPATIBLE ({info['reason']})"
        log.info("GPU check [%s]: %s", k, status)
    return {"pytest": "passed", "gpu_compatibility": gpu_report}


def main():
    parser = argparse.ArgumentParser(description="IndicRAG-QA Master Pipeline")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages and valid outputs")
    parser.add_argument("--prepare-only", action="store_true", help="Run smoke tests, preprocessing, and dataset preparation only")
    args = parser.parse_args()

    state = load(STATE_PATH) if (args.resume and STATE_PATH.exists()) else {"started_at": datetime.now().isoformat(), "completed": [], "skipped": [], "blockers": []}

    def done(stage: str) -> bool:
        return args.resume and stage in state.get("completed", [])

    def mark_done(stage: str, info=None):
        if stage not in state["completed"]:
            state["completed"].append(stage)
        if info is not None:
            state.setdefault("details", {})[stage] = info
        save_state(state)

    try:
        # Stage 1: Smoke tests & hardware check
        smoke_info = run_smoke_tests()
        mark_done("smoke_tests", smoke_info)

        # Stage 2: Preprocess ICAR PDFs
        if done("preprocess") and (PROC / "passages.jsonl").exists() and (PROC / "preprocessing_report.json").exists():
            log.info("Reusing completed preprocessing outputs.")
            prep_report = load(PROC / "preprocessing_report.json")
        else:
            from indicrag.preprocess import preprocess_icar
            log.info("Running ICAR PDF preprocessing (with PyMuPDF Tesseract OCR)...")
            prep_report = preprocess_icar()
            if (PROC / "passage_review_queue.jsonl").exists():
                import pandas as pd
                rq = read_jsonl(PROC / "passage_review_queue.jsonl")
                if rq:
                    pd.DataFrame(rq).to_csv(PROC / "human_review_passages.csv", index=False, encoding="utf-8-sig")
            mark_done("preprocess", prep_report)

        # Stage 3: Prepare & verify existing datasets
        if done("prepare_datasets") and (PROC / "kcc_validation_report.json").exists():
            log.info("Reusing existing prepared datasets.")
        else:
            from indicrag import data as data_mod
            if not (PROC / "aux_train.jsonl").exists() or not (PROC / "indicqa_diagnostic.jsonl").exists():
                log.info("Preparing auxiliary datasets...")
                data_mod.auxiliary()
            if not (PROC / "indic_kcc_external.jsonl").exists():
                log.info("Preparing external benchmark...")
                data_mod.external()
            if not (PROC / "kcc_questions_private.jsonl").exists():
                log.info("Preparing KCC question patterns...")
                data_mod.kcc()
            kcc_rep = data_mod.validate_kcc_and_external()
            ds_info = {
                "passages": len(read_jsonl(PROC / "passages.jsonl")),
                "aux_train": len(read_jsonl(PROC / "aux_train.jsonl")) if (PROC / "aux_train.jsonl").exists() else 0,
                "indicqa_diagnostic": len(read_jsonl(PROC / "indicqa_diagnostic.jsonl")) if (PROC / "indicqa_diagnostic.jsonl").exists() else 0,
                "indic_kcc_external": len(read_jsonl(PROC / "indic_kcc_external.jsonl")) if (PROC / "indic_kcc_external.jsonl").exists() else 0,
                "kcc_questions_private": len(read_jsonl(PROC / "kcc_questions_private.jsonl")) if (PROC / "kcc_questions_private.jsonl").exists() else 0,
                "kcc_validation": kcc_rep,
            }
            mark_done("prepare_datasets", ds_info)

        if args.prepare_only:
            log.info("--prepare-only specified. Stopping after preparation stages.")
            dump(RES / "preparation_report.json", state)
            dump(RES / "pipeline_report.json", state)
            return

        # Stage 4: Quality Gate before expensive training
        reviewed_path = PROC / "qa_reviewed.jsonl"
        draft_path = PROC / "qa_draft.jsonl"
        if not reviewed_path.exists():
            if not draft_path.exists():
                log.info("Generating draft QA dataset (qa_draft.jsonl)...")
                from indicrag.draft import main as draft_main
                draft_main(C["draft_groups"])
                mark_done("draft_qa")
            msg = "Human review required: data/processed/qa_reviewed.jsonl not found. Review qa_draft.jsonl and passage_review_queue.jsonl before expensive training."
            log.warning(msg)
            state["blockers"].append(msg)
            dump(RES / "pipeline_report.json", state)
            return

        # Stage 5: Dataset splitting & leakage verification
        if not (done("split") and (PROC / "train.jsonl").exists() and (PROC / "val.jsonl").exists() and (PROC / "test.jsonl").exists()):
            from indicrag.data import split as split_data, verify_splits
            split_data(allow_draft=False)
            leak_rep = verify_splits()
            mark_done("split", {"split_report": load(PROC / "split_report.json"), "leakage_report": leak_rep})

        # Stage 6: Embedding fine-tuning
        if (ART / "e5_ft").exists():
            log.info("Reusing existing e5_ft checkpoint.")
            mark_done("train_embed", {"reused": True})
        else:
            from indicrag.train import train_embed
            train_embed()
            mark_done("train_embed", {"reused": False})

        # Stage 7: Build FAISS & lexical indexes
        if not (done("build_index") and (ART / "index" / "manifest.json").exists()):
            from indicrag.retrieval import build
            build(["minilm", "muril", "indicbert", "e5", "bge", "e5_ft"])
            mark_done("build_index")

        # Stage 8: Retrieval evaluation
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if not (done("retrieve") and (RES / "retrieval.jsonl").exists()):
            from indicrag.experiment import METHODS, retrieve
            retrieve(METHODS, device)
            mark_done("retrieve")

        # Stage 9: QLoRA LLM fine-tuning
        train_key = C["train_llm"]
        if (ART / "llm_adapter").exists():
            log.info("Reusing existing llm_adapter checkpoint.")
            mark_done("train_llm", {"reused": True})
        elif smoke_info["gpu_compatibility"][train_key]["compatible"]:
            from indicrag.train import train_llm
            train_llm(train_key)
            mark_done("train_llm", {"reused": False, "model": train_key})
        else:
            msg = f"Skipping train_llm for {train_key}: {smoke_info['gpu_compatibility'][train_key]['reason']}"
            log.warning(msg)
            state["skipped"].append(msg)

        # Stage 10: Generation & NLI verification
        generation_models = [train_key]
        if not smoke_info["gpu_compatibility"][train_key]["compatible"]:
            raise RuntimeError(f"Selected answer model {train_key} is incompatible with this GPU.")
        saved_models = state.get("details", {}).get("generate", {}).get("models")
        if not (done("generate") and saved_models == generation_models and (RES / "generation.jsonl").exists()):
            from indicrag.experiment import generate
            log.info("Generating answers with %s.", train_key)
            generate(generation_models, device, limit=None)
            mark_done("generate", {"models": generation_models})

        # Stage 11: Evaluation & Visualizations
        from indicrag.evaluate import compute_all_metrics
        eval_summary = compute_all_metrics()
        mark_done("evaluate", eval_summary)
        dump(RES / "pipeline_report.json", state)
        log.info("Pipeline completed successfully.")

    except Exception as e:
        log.exception("Pipeline failed: %s", e)
        state["blockers"].append(str(e))
        save_state(state)
        raise


if __name__ == "__main__":
    main()
