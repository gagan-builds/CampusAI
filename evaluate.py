"""
evaluate.py - Machine Learning Evaluation Script for CampusAI.

Evaluates the real SentenceTransformer + NLTK + ContextManager pipeline
against dataset/test_questions.json (60 independent test queries covering
rephrased, spelling_mistake, short, follow_up, and unrelated questions).

Outputs:
- results/evaluation_results.csv
- results/evaluation_summary.json
- results/graphs/confusion_matrix.png
- results/graphs/similarity_distribution.png
- results/graphs/performance_by_type.png
"""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)

from chatbot import CampusAIChatbot
from config import Config
from database import DatabaseManager


def run_evaluation(
    high_threshold: float = Config.HIGH_CONFIDENCE_THRESHOLD,
    medium_threshold: float = Config.MEDIUM_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """Run end-to-end evaluation on dataset/test_questions.json and save artifacts."""
    Config.ensure_directories()

    with open(Config.TEST_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        test_questions: List[Dict[str, Any]] = json.load(f)

    # Use an isolated temporary SQLite database so evaluation never pollutes live logs
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        eval_db_path = Path(tmpdir) / "eval_chatbot.db"
        db = DatabaseManager(db_path=eval_db_path)
        db.init_db(seed_faqs=True, seed_admin=False)

        bot = CampusAIChatbot(
            db_manager=db,
            high_threshold=high_threshold,
            medium_threshold=medium_threshold,
            preload_model=True,
        )

        records: List[Dict[str, Any]] = []

        for item in test_questions:
            qid = item["id"]
            qtype = item["type"]
            question = item["question"]
            expected_faq_id = item.get("expected_faq_id")
            expected_cat = item.get("expected_category", "Unknown")
            is_unknown = bool(item.get("is_unknown", False))

            conv_id = f"eval-{qid}"
            bot.context_manager.reset_context(conv_id)

            # Seed prior turn if this is a follow-up test case
            if item.get("previous_question"):
                bot.process_query(
                    item["previous_question"],
                    conversation_id=conv_id,
                    persist_to_db=False,
                )

            result = bot.process_query(
                question,
                conversation_id=conv_id,
                persist_to_db=False,
            )

            predicted_faq_id = result["matched_faq_id"]
            status = result["status"]
            sim_score = result["similarity_score"]

            if status == "matched" and predicted_faq_id:
                predicted_cat = result["matched_category"] or "Unknown"
            else:
                predicted_cat = "Unknown"

            if is_unknown:
                top1_correct = status == "fallback"
                category_correct = predicted_cat == "Unknown"
            else:
                top1_correct = predicted_faq_id == expected_faq_id
                category_correct = predicted_cat == expected_cat

            records.append(
                {
                    "id": qid,
                    "type": qtype,
                    "previous_question": item.get("previous_question") or "",
                    "question": question,
                    "resolved_query": result["resolved_query"],
                    "expected_faq_id": expected_faq_id or "NONE",
                    "predicted_faq_id": predicted_faq_id or "NONE",
                    "expected_category": expected_cat,
                    "predicted_category": predicted_cat,
                    "status": status,
                    "similarity_score": sim_score,
                    "response_time_ms": round(result["response_time"] * 1000, 2),
                    "is_unknown": is_unknown,
                    "top1_correct": top1_correct,
                    "category_correct": category_correct,
                }
            )

    df = pd.DataFrame(records)
    df.to_csv(Config.EVALUATION_CSV_PATH, index=False, encoding="utf-8")

    # Compute core metrics
    in_scope_df = df[~df["is_unknown"]]
    unknown_df = df[df["is_unknown"]]

    top1_accuracy = float(in_scope_df["top1_correct"].mean()) if len(in_scope_df) else 0.0
    overall_accuracy = float(df["top1_correct"].mean())
    category_accuracy = float(df["category_correct"].mean())
    unknown_detection_rate = (
        float((unknown_df["status"] == "fallback").mean())
        if len(unknown_df)
        else 0.0
    )
    avg_response_time_ms = float(df["response_time_ms"].mean())

    # Precision, Recall, F1-score over categories (weighted & macro)
    labels = sorted(
        list(set(df["expected_category"]).union(set(df["predicted_category"])))
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        df["expected_category"],
        df["predicted_category"],
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        df["expected_category"],
        df["predicted_category"],
        labels=labels,
        average="macro",
        zero_division=0,
    )

    by_type = {}
    for qtype, group in df.groupby("type"):
        by_type[qtype] = {
            "count": int(len(group)),
            "accuracy": round(float(group["top1_correct"].mean()), 4),
            "avg_similarity": round(float(group["similarity_score"].mean()), 4),
            "avg_response_ms": round(float(group["response_time_ms"].mean()), 2),
        }

    summary = {
        "total_test_questions": int(len(df)),
        "in_scope_questions": int(len(in_scope_df)),
        "unknown_questions": int(len(unknown_df)),
        "high_threshold": high_threshold,
        "medium_threshold": medium_threshold,
        "top1_retrieval_accuracy_in_scope": round(top1_accuracy, 4),
        "overall_accuracy": round(overall_accuracy, 4),
        "category_accuracy": round(category_accuracy, 4),
        "precision_weighted": round(float(prec_w), 4),
        "recall_weighted": round(float(rec_w), 4),
        "f1_score_weighted": round(float(f1_w), 4),
        "precision_macro": round(float(prec_m), 4),
        "recall_macro": round(float(rec_m), 4),
        "f1_score_macro": round(float(f1_m), 4),
        "unknown_detection_rate": round(unknown_detection_rate, 4),
        "avg_response_time_ms": round(avg_response_time_ms, 2),
        "breakdown_by_type": by_type,
    }

    summary_path = Config.RESULTS_DIR / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate Graphs
    _generate_confusion_matrix_plot(df, labels, Config.GRAPHS_DIR / "confusion_matrix.png")
    _generate_similarity_plot(
        df,
        high_threshold,
        medium_threshold,
        Config.GRAPHS_DIR / "similarity_distribution.png",
    )
    _generate_performance_by_type_plot(
        by_type, Config.GRAPHS_DIR / "performance_by_type.png"
    )

    return summary


def _generate_confusion_matrix_plot(
    df: pd.DataFrame, labels: List[str], out_path: Path
) -> None:
    """Plot and save confusion matrix for FAQ categories."""
    cm = confusion_matrix(
        df["expected_category"], df["predicted_category"], labels=labels
    )
    plt.figure(figsize=(13, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )
    plt.title("CampusAI Category Confusion Matrix (Test Questions)", fontsize=13, pad=12)
    plt.xlabel("Predicted Category", fontsize=11)
    plt.ylabel("Expected Category", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _generate_similarity_plot(
    df: pd.DataFrame,
    high_threshold: float,
    medium_threshold: float,
    out_path: Path,
) -> None:
    """Plot similarity score distribution for in-scope vs unrelated questions."""
    plt.figure(figsize=(9, 5.2))
    in_scope_scores = df[~df["is_unknown"]]["similarity_score"]
    unknown_scores = df[df["is_unknown"]]["similarity_score"]

    bins = np.linspace(0.0, 1.0, 21)
    plt.hist(
        in_scope_scores,
        bins=bins,
        alpha=0.72,
        label="In-Scope College Questions",
        color="#2563eb",
        edgecolor="#ffffff",
    )
    plt.hist(
        unknown_scores,
        bins=bins,
        alpha=0.75,
        label="Unrelated / Out-of-Scope Questions",
        color="#dc2626",
        edgecolor="#ffffff",
    )
    plt.axvline(
        medium_threshold,
        color="#d97706",
        linestyle="--",
        linewidth=1.6,
        label=f"Medium Threshold ({medium_threshold:.2f})",
    )
    plt.axvline(
        high_threshold,
        color="#16a34a",
        linestyle="--",
        linewidth=1.6,
        label=f"High Threshold ({high_threshold:.2f})",
    )
    plt.title("Cosine Similarity Score Distribution", fontsize=13, pad=10)
    plt.xlabel("Cosine Similarity Score", fontsize=11)
    plt.ylabel("Number of Test Questions", fontsize=11)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _generate_performance_by_type_plot(
    by_type: Dict[str, Dict[str, Any]], out_path: Path
) -> None:
    """Plot accuracy and average cosine similarity across test question categories."""
    types = list(by_type.keys())
    accuracies = [by_type[t]["accuracy"] * 100 for t in types]
    avg_sims = [by_type[t]["avg_similarity"] * 100 for t in types]

    x = np.arange(len(types))
    width = 0.36

    plt.figure(figsize=(9.5, 5.2))
    bars1 = plt.bar(
        x - width / 2, accuracies, width, label="Accuracy (%)", color="#2563eb"
    )
    bars2 = plt.bar(
        x + width / 2, avg_sims, width, label="Avg Similarity (x100)", color="#60a5fa"
    )

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.2,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.xticks(x, [t.replace("_", " ").title() for t in types])
    plt.ylim(0, 114)
    plt.ylabel("Score / Percentage")
    plt.title("Performance Breakdown by Test Question Type", fontsize=13, pad=10)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


if __name__ == "__main__":
    results = run_evaluation()
    print("=== CampusAI Model Evaluation Summary ===")
    print(json.dumps(results, indent=2))
