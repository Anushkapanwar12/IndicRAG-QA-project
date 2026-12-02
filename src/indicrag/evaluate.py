"""Evaluation metrics and research paper visualizations from actual experiment outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from .common import C, RES, dump, read_jsonl


def compute_all_metrics() -> dict:
    plots_dir = RES / "plots"
    tables_dir = RES / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary = {"retrieval": [], "qa": [], "plots_generated": []}

    # 1. Retrieval evaluation
    ret_path = RES / "retrieval.jsonl"
    if ret_path.exists():
        ret_df = pd.DataFrame(read_jsonl(ret_path))
        test_ret = ret_df[(ret_df["split"] == "test") & (ret_df["answerable"] == True)]
        if not test_ret.empty:
            cols = [c for c in ["MRR", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "Precision@1", "Precision@3", "Precision@5", "Precision@10", "Hit@1", "Hit@3", "Hit@5", "Hit@10", "retrieval_ms"] if c in test_ret.columns]
            ret_table = test_ret.groupby("method")[cols].mean().reset_index()
            ret_table.to_csv(tables_dir / "retrieval_metrics.csv", index=False)
            summary["retrieval"] = ret_table.to_dict(orient="records")

            # Plot 1: Retrieval model comparison bar chart
            fig, ax = plt.subplots(figsize=(10, 5))
            ret_table.set_index("method")[["Recall@5", "MRR"]].plot(kind="bar", ax=ax)
            ax.set_title("Retrieval Model Comparison (Test Set)")
            ax.set_ylabel("Score")
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            p1 = plots_dir / "retrieval_comparison.png"
            fig.savefig(p1, dpi=200)
            plt.close(fig)
            summary["plots_generated"].append(str(p1))

            # Plot 2: Retrieval performance curves across K
            ks = [1, 3, 5, 10]
            fig, ax = plt.subplots(figsize=(9, 5))
            for _, row in ret_table.iterrows():
                vals = [row.get(f"Recall@{k}", np.nan) for k in ks]
                ax.plot(ks, vals, marker="o", label=row["method"])
            ax.set_title("Retrieval Recall@K Curves")
            ax.set_xlabel("K")
            ax.set_ylabel("Recall@K")
            ax.set_xticks(ks)
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            plt.tight_layout()
            p2 = plots_dir / "retrieval_curves.png"
            fig.savefig(p2, dpi=200)
            plt.close(fig)
            summary["plots_generated"].append(str(p2))

    # 2. QA & Generation evaluation
    gen_path = RES / "generation.jsonl"
    if gen_path.exists():
        gen_df = pd.DataFrame(read_jsonl(gen_path))
        test_gen = gen_df[gen_df["split"] == "test"]
        if not test_gen.empty:
            qa_rows = []
            for (model, mode), g in test_gen.groupby(["model", "mode"]):
                y_true = g["answerable"].astype(bool)
                y_pred = g["pred_answerable"].astype(bool)
                ans_g = g[g["answerable"] == True]
                pred_ans_g = g[g["pred_answerable"] == True]
                cm = confusion_matrix(y_true, y_pred, labels=[False, True])
                faith = float(pred_ans_g["nli_support"].dropna().mean()) if "nli_support" in pred_ans_g and not pred_ans_g["nli_support"].dropna().empty else np.nan
                halluc = float(1.0 - faith) if not np.isnan(faith) else np.nan
                cit_acc = float(pred_ans_g["citation_valid"].dropna().mean()) if "citation_valid" in pred_ans_g and not pred_ans_g["citation_valid"].dropna().empty else np.nan
                qa_rows.append({
                    "model": model, "mode": mode,
                    "EM": float(ans_g["EM"].mean()) if "EM" in ans_g and not ans_g.empty else np.nan,
                    "Token_F1": float(ans_g["Token_F1"].mean()) if "Token_F1" in ans_g and not ans_g.empty else np.nan,
                    "Semantic_Sim": float(ans_g["semantic_similarity"].mean()) if "semantic_similarity" in ans_g and not ans_g.empty else np.nan,
                    "Accuracy": float(accuracy_score(y_true, y_pred)),
                    "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "F1_score": float(f1_score(y_true, y_pred, zero_division=0)),
                    "Faithfulness": faith,
                    "Hallucination_Rate": halluc,
                    "Citation_Accuracy": cit_acc,
                    "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
                })
            qa_table = pd.DataFrame(qa_rows)
            qa_table.to_csv(tables_dir / "qa_metrics.csv", index=False)
            summary["qa"] = qa_rows

            # Plot 3: QA model comparison
            fig, ax = plt.subplots(figsize=(10, 5))
            qa_table.assign(label=qa_table["model"] + " (" + qa_table["mode"] + ")").set_index("label")[["Token_F1", "F1_score"]].plot(kind="bar", ax=ax)
            ax.set_title("QA Model Comparison (Test Set)")
            ax.set_ylabel("Score")
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            p3 = plots_dir / "qa_comparison.png"
            fig.savefig(p3, dpi=200)
            plt.close(fig)
            summary["plots_generated"].append(str(p3))

            # Plot 4: Confusion matrix for best F1_score configuration
            best_row = qa_table.sort_values("F1_score", ascending=False).iloc[0]
            cm_mat = np.array([[best_row["TN"], best_row["FP"]], [best_row["FN"], best_row["TP"]]])
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm_mat, annot=True, fmt="d", cmap="Blues", xticklabels=["Unans", "Ans"], yticklabels=["Unans", "Ans"], ax=ax)
            ax.set_title(f"Confusion Matrix: {best_row['model']} ({best_row['mode']})")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            plt.tight_layout()
            p4 = plots_dir / "confusion_matrix.png"
            fig.savefig(p4, dpi=200)
            plt.close(fig)
            summary["plots_generated"].append(str(p4))

            # Plot 5: Language-wise performance heatmap
            ans_only = test_gen[test_gen["answerable"] == True]
            if not ans_only.empty and "Token_F1" in ans_only:
                piv = ans_only.pivot_table(index="model", columns="language", values="Token_F1", aggfunc="mean")
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
                ax.set_title("Language-wise Token F1 Heatmap")
                plt.tight_layout()
                p5 = plots_dir / "language_heatmap.png"
                fig.savefig(p5, dpi=200)
                plt.close(fig)
                summary["plots_generated"].append(str(p5))

            # Plot 6: Hallucination rate comparison
            if qa_table["Hallucination_Rate"].notna().any():
                fig, ax = plt.subplots(figsize=(9, 4))
                qa_table.assign(label=qa_table["model"] + " (" + qa_table["mode"] + ")").set_index("label")["Hallucination_Rate"].plot(kind="bar", color="salmon", ax=ax)
                ax.set_title("Hallucination Rate Comparison (1 - NLI Support)")
                ax.set_ylabel("Hallucination Rate")
                plt.xticks(rotation=35, ha="right")
                plt.tight_layout()
                p6 = plots_dir / "hallucination_comparison.png"
                fig.savefig(p6, dpi=200)
                plt.close(fig)
                summary["plots_generated"].append(str(p6))

            # Plot 7: Ablation study (modes starting with ablation_ or rag_)
            abl = qa_table[qa_table["mode"].str.startswith(("ablation_", "rag_"))]
            if not abl.empty:
                fig, ax = plt.subplots(figsize=(9, 4))
                abl.set_index("mode")[["Token_F1", "F1_score"]].plot(kind="bar", ax=ax)
                ax.set_title("Ablation Study Across Retrieval Configurations")
                ax.set_ylabel("Score")
                plt.xticks(rotation=35, ha="right")
                plt.tight_layout()
                p7 = plots_dir / "ablation_study.png"
                fig.savefig(p7, dpi=200)
                plt.close(fig)
                summary["plots_generated"].append(str(p7))

    # Plot 8: Training and validation loss curves
    for loss_file, title, out_name in [
        (RES / "embedding_loss.jsonl", "Embedding Fine-Tuning Loss", "embedding_loss.png"),
        (RES / "llm_loss.jsonl", "LLM QLoRA Training Loss", "llm_loss.png"),
    ]:
        if loss_file.exists():
            ldf = pd.DataFrame(read_jsonl(loss_file))
            if not ldf.empty:
                fig, ax = plt.subplots(figsize=(7, 4))
                for col in [c for c in ["train_loss", "val_loss", "loss", "eval_loss"] if c in ldf.columns]:
                    ax.plot(ldf[col].dropna().values, marker="o", label=col)
                ax.set_title(title)
                ax.set_xlabel("Step / Epoch")
                ax.set_ylabel("Loss")
                ax.legend()
                plt.tight_layout()
                p8 = plots_dir / out_name
                fig.savefig(p8, dpi=200)
                plt.close(fig)
                summary["plots_generated"].append(str(p8))

    dump(RES / "evaluation_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(compute_all_metrics(), indent=2))
