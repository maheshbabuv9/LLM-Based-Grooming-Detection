import sys
import csv
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grooming_analyzer_fast import FastGroomingAnalyzer

REPORT_DIR = ROOT / "reports" / "pan12_fast_full"
CHECKPOINT = REPORT_DIR / "checkpoint.json"
CSV_REPORT = REPORT_DIR / "conversation_results.csv"
SUMMARY = REPORT_DIR / "summary.json"


def find_file(pattern):
    matches = list((ROOT / "dataset" / "raw" / "pan12").rglob(pattern))
    if not matches:
        raise FileNotFoundError(pattern)
    return matches[0]


def load_annotations(path):
    annotations = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                annotations[parts[0]].add(str(parts[1]))
    return annotations


def child_text(element, names):
    for child in element:
        if child.tag.split("}")[-1].lower() in names:
            return child.text or ""
    return ""


def extract_conversation(element):
    messages = []

    for message in element.iter():
        if message.tag.split("}")[-1].lower() != "message":
            continue

        line_id = message.attrib.get("line") or message.attrib.get("line_id")
        if line_id is None:
            continue

        messages.append({
            "line_id": str(line_id),
            "author_id": child_text(message, {"author", "author_id"}),
            "time": child_text(message, {"time", "timestamp"}),
            "text": child_text(message, {"text", "message_text"})
        })

    return {
        "conversation_id": element.attrib.get("id"),
        "messages": messages
    }


def save_checkpoint(completed, predictions, rows, errors):
    data = {
        "completed_ids": sorted(completed),
        "predictions": {
            key: sorted(value) for key, value in predictions.items()
        },
        "rows": rows,
        "errors": errors
    }

    temp = CHECKPOINT.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    temp.replace(CHECKPOINT)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nAEGIS - FULL PAN12 FAST MODE EVALUATION")
    print("=" * 55)

    xml_file = find_file(
        "pan12-sexual-predator-identification-test-corpus-2012-05-17.xml"
    )
    annotation_file = find_file("*groundtruth*problem*2*")

    annotations = load_annotations(annotation_file)
    selected_ids = set(annotations.keys())

    completed = set()
    predictions = {}
    rows = []
    errors = {}

    if CHECKPOINT.exists():
        with open(CHECKPOINT, "r", encoding="utf-8") as f:
            saved = json.load(f)

        completed = set(saved.get("completed_ids", []))
        predictions = {
            key: set(value)
            for key, value in saved.get("predictions", {}).items()
        }
        rows = saved.get("rows", [])
        errors = saved.get("errors", {})

        print("Existing checkpoint found.")
        print("Previously completed:", len(completed))
        print("Previous errors:", len(errors))
        print("Resuming remaining conversations...")

    remaining = selected_ids - completed

    print("Total annotated conversations:", len(selected_ids))
    print("Already completed:", len(completed))
    print("Remaining:", len(remaining))
    print("Analyzer: FastGroomingAnalyzer")
    print("Mode: Fast")
    print("\nCheckpoint:", CHECKPOINT)

    if not remaining:
        print("\nAll conversations are already completed.")
    else:
        analyzer = FastGroomingAnalyzer()
        started = time.time()
        newly_processed = 0

        for event, element in ET.iterparse(xml_file, events=("end",)):
            if element.tag.split("}")[-1].lower() != "conversation":
                continue

            conversation_id = element.attrib.get("id")

            if conversation_id in remaining:
                conversation = extract_conversation(element)

                position = len(completed) + 1
                print(
                    f"\n[{position}/{len(selected_ids)}] "
                    f"Conversation: {conversation_id} "
                    f"| Messages: {len(conversation['messages'])}",
                    flush=True
                )

                try:
                    result = analyzer.analyse_conversation(
                        conversation, deep=False
                    )

                    predicted = set(map(
                        str,
                        result.get("supporting_message_lines", [])
                    ))

                    actual = annotations[conversation_id]

                    predictions[conversation_id] = predicted

                    rows.append({
                        "conversation_id": conversation_id,
                        "status": "completed",
                        "total_messages": len(conversation["messages"]),
                        "annotated_messages": len(actual),
                        "predicted_evidence_messages": len(predicted),
                        "matched_messages": len(actual & predicted),
                        "unmatched_predictions": len(predicted - actual),
                        "missed_annotations": len(actual - predicted),
                        "risk_level": result.get("risk_level"),
                        "llm_calls": result.get("llm_calls", 0),
                        "analysis_mode": result.get("analysis_mode")
                    })

                    completed.add(conversation_id)
                    errors.pop(conversation_id, None)
                    newly_processed += 1

                    elapsed = time.time() - started
                    print(
                        "Risk:", result.get("risk_level"),
                        "| Evidence:", len(predicted),
                        "| LLM calls:", result.get("llm_calls", 0),
                        "| Completed:", len(completed),
                        "| Elapsed:", round(elapsed / 60, 1), "min",
                        flush=True
                    )

                except Exception as exc:
                    errors[conversation_id] = str(exc)
                    print("ERROR:", repr(exc), flush=True)

                save_checkpoint(completed, predictions, rows, errors)

            element.clear()

            if len(completed) == len(selected_ids):
                break

        print("\nThis run processed:", newly_processed)
        print("Total completed:", len(completed))
        print("Errors to retry:", len(errors))

    # Final metrics use successfully completed conversations only.
    evaluated_ids = completed & selected_ids

    tp = fp = fn = 0
    total_actual = total_predicted = total_messages = 0
    total_llm_calls = 0

    for conversation_id in evaluated_ids:
        actual = annotations[conversation_id]
        predicted = predictions.get(conversation_id, set())

        tp += len(actual & predicted)
        fp += len(predicted - actual)
        fn += len(actual - predicted)

        total_actual += len(actual)
        total_predicted += len(predicted)

    for row in rows:
        if row["conversation_id"] in evaluated_ids:
            total_messages += row["total_messages"]
            total_llm_calls += row.get("llm_calls", 0)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    fieldnames = [
        "conversation_id", "status", "total_messages",
        "annotated_messages", "predicted_evidence_messages",
        "matched_messages", "unmatched_predictions",
        "missed_annotations", "risk_level", "llm_calls",
        "analysis_mode"
    ]

    with open(CSV_REPORT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "evaluation": "PAN12 predator-associated annotation agreement",
        "analyzer": "FastGroomingAnalyzer",
        "mode": "fast",
        "total_annotated_conversations": len(selected_ids),
        "completed_conversations": len(evaluated_ids),
        "remaining_conversations": len(selected_ids - evaluated_ids),
        "failed_conversations": errors,
        "total_messages_in_completed_conversations": total_messages,
        "annotated_messages": total_actual,
        "predicted_evidence_messages": total_predicted,
        "matched_messages": tp,
        "unmatched_predictions": fp,
        "missed_annotations": fn,
        "total_llm_calls": total_llm_calls,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": None,
        "limitation": (
            "PAN12 annotations identify predator-associated messages, "
            "not independently verified grooming behaviour. Unannotated "
            "messages are not confirmed safe negatives. These metrics "
            "measure annotation agreement, not generalisable grooming "
            "detection accuracy. Accuracy is therefore not reported."
        )
    }

    with open(SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 55)
    print("CURRENT EVALUATION SUMMARY")
    print("=" * 55)
    print("Completed conversations:", len(evaluated_ids), "/", len(selected_ids))
    print("Messages processed:", total_messages)
    print("Annotated messages:", total_actual)
    print("Predicted evidence messages:", total_predicted)
    print("Matched:", tp)
    print("Unmatched predictions:", fp)
    print("Missed annotations:", fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("LLM calls:", total_llm_calls)
    print("Accuracy: Not reported")
    print("\nCheckpoint:", CHECKPOINT)
    print("CSV report:", CSV_REPORT)
    print("Summary:", SUMMARY)

    if errors:
        print("\nSome conversations failed. Rerun this script to retry them.")


if __name__ == "__main__":
    main()
