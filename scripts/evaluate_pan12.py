"""
AEGIS PAN12 exploratory evaluation.

IMPORTANT:
PAN12 labels whether a message was authored by a listed predator.
They are NOT direct labels for grooming behaviour. The metrics printed by
this script measure agreement with predator-authorship annotations only.
They must not be reported as grooming-detection accuracy.

Run from the project root:
    python scripts/evaluate_pan12.py
Optional:
    python scripts/evaluate_pan12.py --positive-conversations 10 --negative-conversations 10 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATASET = ROOT / "dataset" / "processed" / "pan12_cleaned_conversations.jsonl"
REPORTS = ROOT / "reports"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from conversation_progression_analyzer import ConversationProgressionAnalyzer


def sample_conversations(path: Path, n_positive: int, n_negative: int, seed: int):
    """Reservoir-sample conversations with/without any predator-authored messages."""
    rng = random.Random(seed)
    reservoirs = {"positive": [], "negative": []}
    seen = Counter()

    with path.open("r", encoding="utf-8") as handle:
        for row_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                conversation = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"Skipping malformed JSON at line {row_number}: {exc}")
                continue

            messages = conversation.get("messages", [])
            has_predator = any(m.get("author_is_listed_predator") is True for m in messages)
            group = "positive" if has_predator else "negative"
            seen[group] += 1
            limit = n_positive if group == "positive" else n_negative
            bucket = reservoirs[group]

            if len(bucket) < limit:
                bucket.append(conversation)
            else:
                replacement = rng.randrange(seen[group])
                if replacement < limit:
                    bucket[replacement] = conversation

    if len(reservoirs["positive"]) < n_positive:
        raise RuntimeError("Not enough positive conversations for requested sample.")
    if len(reservoirs["negative"]) < n_negative:
        raise RuntimeError("Not enough negative conversations for requested sample.")

    selected = reservoirs["positive"] + reservoirs["negative"]
    rng.shuffle(selected)
    return selected, seen


def safe_bool(value):
    return value is True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive-conversations", type=int, default=10)
    parser.add_argument("--negative-conversations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    print("AEGIS PAN12 exploratory evaluation")
    print("Dataset:", DATASET)
    print("Sampling conversations. This reads the JSONL file once...")
    sample, population_counts = sample_conversations(
        DATASET, args.positive_conversations, args.negative_conversations, args.seed
    )
    print("Population conversations by stratum:", dict(population_counts))
    print("Selected conversations:", len(sample))
    print("Seed:", args.seed)
    print("\nStarting local LLM analysis. This may take several minutes.")

    analyzer = ConversationProgressionAnalyzer()
    prediction_rows = []
    conversation_rows = []
    started = time.time()

    for index, conversation in enumerate(sample, 1):
        cid = str(conversation.get("conversation_id", f"sample_{index}"))
        messages = conversation.get("messages", [])
        print(f"\n[{index}/{len(sample)}] {cid} | {len(messages)} messages")

        try:
            result = analyzer.analyse_conversation(conversation, deep=False)
            predicted_lines = {
                str(item.get("line_id"))
                for item in result.get("evidence_details", [])
                if item.get("line_id") is not None
            }
            # A line is predicted positive if the model returns validated
            # evidence for that source line in any category.
            tp = fp = fn = tn = 0
            for message in messages:
                line_id = str(message.get("line_id", ""))
                gold = safe_bool(message.get("author_is_listed_predator"))
                predicted = line_id in predicted_lines
                if predicted and gold:
                    tp += 1
                elif predicted and not gold:
                    fp += 1
                elif not predicted and gold:
                    fn += 1
                else:
                    tn += 1

                prediction_rows.append({
                    "conversation_id": cid,
                    "line_id": line_id,
                    "author_id": message.get("author_id", ""),
                    "gold_predator_authored": int(gold),
                    "model_evidence_found": int(predicted),
                    "message_text": str(message.get("text", "")).replace("\n", " "),
                })

            conversation_rows.append({
                "conversation_id": cid,
                "gold_conversation_group": (
                    "contains_predator_authored_messages"
                    if any(safe_bool(m.get("author_is_listed_predator")) for m in messages)
                    else "no_predator_authored_messages"
                ),
                "messages": len(messages),
                "predicted_evidence_lines": len(predicted_lines),
                "risk_score_heuristic": result.get("risk_score", ""),
                "risk_level_heuristic": result.get("risk_level", ""),
                "model_confidence": result.get("confidence", ""),
                "llm_calls": result.get("llm_calls", ""),
                "analysis_error": "",
            })
            print(
                f"Completed: evidence lines={len(predicted_lines)}, "
                f"heuristic score={result.get('risk_score')}, "
                f"LLM calls={result.get('llm_calls')}"
            )

        except Exception as exc:
            conversation_rows.append({
                "conversation_id": cid,
                "gold_conversation_group": "analysis_failed",
                "messages": len(messages),
                "predicted_evidence_lines": "",
                "risk_score_heuristic": "",
                "risk_level_heuristic": "",
                "model_confidence": "",
                "llm_calls": "",
                "analysis_error": repr(exc),
            })
            print("ANALYSIS ERROR:", repr(exc))

    # Calculate pooled message-level agreement on successfully processed conversations.
    tp = fp = fn = tn = 0
    for row in prediction_rows:
        gold = bool(row["gold_predator_authored"])
        pred = bool(row["model_evidence_found"])
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and gold:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if prediction_rows else 0.0

    REPORTS.mkdir(parents=True, exist_ok=True)
    pred_path = REPORTS / "pan12_eval_message_predictions.csv"
    conv_path = REPORTS / "pan12_eval_conversation_results.csv"
    summary_path = REPORTS / "pan12_eval_summary.txt"

    if prediction_rows:
        with pred_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0].keys()))
            writer.writeheader()
            writer.writerows(prediction_rows)

    if conversation_rows:
        with conv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(conversation_rows[0].keys()))
            writer.writeheader()
            writer.writerows(conversation_rows)

    elapsed = time.time() - started
    summary = [
        "AEGIS PAN12 EXPLORATORY EVALUATION",
        "===================================",
        f"Random seed: {args.seed}",
        f"Positive conversations requested: {args.positive_conversations}",
        f"Negative conversations requested: {args.negative_conversations}",
        f"Conversations sampled: {len(sample)}",
        f"Conversations successfully analyzed: {sum(not r.get('analysis_error') for r in conversation_rows)}",
        f"Message predictions evaluated: {len(prediction_rows)}",
        f"TP={tp} | FP={fp} | FN={fn} | TN={tn}",
        f"Precision={precision:.4f}",
        f"Recall={recall:.4f}",
        f"F1={f1:.4f}",
        f"Accuracy={accuracy:.4f}",
        f"Elapsed seconds={elapsed:.1f}",
        "",
        "CRITICAL INTERPRETATION:",
        "These are exploratory agreement metrics against PAN12 predator-authorship labels.",
        "They are NOT grooming-behaviour accuracy, and must not be presented as such.",
        "A model evidence line is compared with whether the message author is listed as a predator.",
        "PAN12 unmarked messages are not proof of safe content; predator-authored messages are not",
        "automatically grooming acts. The sample is small and is not an independent benchmark.",
    ]
    summary_text = "\n".join(summary)
    summary_path.write_text(summary_text, encoding="utf-8")

    print("\n" + summary_text)
    print("\nSaved reports:")
    print(pred_path)
    print(conv_path)
    print(summary_path)


if __name__ == "__main__":
    main()

