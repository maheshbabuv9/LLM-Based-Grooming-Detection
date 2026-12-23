import sys
import csv
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grooming_analyzer_fast import FastGroomingAnalyzer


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


def main():
    print("\nAEGIS - PAN12 FAST MODE PILOT")
    print("=" * 45)

    xml_file = find_file(
        "pan12-sexual-predator-identification-test-corpus-2012-05-17.xml"
    )
    annotation_file = find_file("*groundtruth*problem*2*")

    annotations = load_annotations(annotation_file)

    rng = random.Random(42)
    selected_ids = sorted(
        rng.sample(sorted(annotations.keys()), min(10, len(annotations)))
    )
    selected_set = set(selected_ids)

    print("Annotated conversations:", len(annotations))
    print("Pilot conversations:", len(selected_ids))
    print("Analyzer: FastGroomingAnalyzer")
    print("Mode: Fast")

    analyzer = FastGroomingAnalyzer()
    predictions = {}
    rows = []
    processed = 0

    for event, element in ET.iterparse(xml_file, events=("end",)):
        if element.tag.split("}")[-1].lower() != "conversation":
            continue

        conversation_id = element.attrib.get("id")

        if conversation_id in selected_set:
            conversation = extract_conversation(element)

            print(
                f"\nProcessing {processed + 1}/{len(selected_ids)}:",
                conversation_id,
                "| Messages:",
                len(conversation["messages"])
            )

            try:
                result = analyzer.analyse_conversation(conversation, deep=False)
                predicted = set(
                    map(str, result.get("supporting_message_lines", []))
                )
                predictions[conversation_id] = predicted

                print("Risk:", result.get("risk_level"))
                print("Evidence lines:", len(predicted))
                print("LLM calls:", result.get("llm_calls", 0))

                status = "completed"

            except Exception as exc:
                predictions[conversation_id] = set()
                status = f"error: {str(exc)}"
                print("ERROR:", exc)

            actual = annotations[conversation_id]
            predicted = predictions[conversation_id]

            rows.append({
                "conversation_id": conversation_id,
                "status": status,
                "total_messages": len(conversation["messages"]),
                "annotated_messages": len(actual),
                "predicted_evidence_messages": len(predicted),
                "matched_messages": len(actual & predicted),
                "unmatched_predictions": len(predicted - actual),
                "missed_annotations": len(actual - predicted)
            })

            processed += 1

        element.clear()

        if processed == len(selected_ids):
            break

    total_actual = sum(len(annotations[c]) for c in selected_ids)
    total_predicted = sum(len(predictions.get(c, set())) for c in selected_ids)

    tp = sum(
        len(annotations[c] & predictions.get(c, set()))
        for c in selected_ids
    )
    fp = sum(
        len(predictions.get(c, set()) - annotations[c])
        for c in selected_ids
    )
    fn = sum(
        len(annotations[c] - predictions.get(c, set()))
        for c in selected_ids
    )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    report_dir = ROOT / "reports" / "pan12_fast_pilot"
    report_dir.mkdir(parents=True, exist_ok=True)

    csv_path = report_dir / "conversation_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "evaluation": "PAN12 annotation agreement pilot",
        "analyzer": "FastGroomingAnalyzer",
        "mode": "fast",
        "random_seed": 42,
        "requested_conversations": len(selected_ids),
        "processed_conversations": processed,
        "annotated_messages": total_actual,
        "predicted_evidence_messages": total_predicted,
        "matched_messages": tp,
        "unmatched_predictions": fp,
        "missed_annotations": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": None,
        "limitation": (
            "PAN12 annotations represent predator-associated messages, "
            "not independently verified grooming-behaviour labels. "
            "Unannotated messages are not confirmed safe negatives. "
            "Therefore conventional accuracy is not reported."
        )
    }

    json_path = report_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 45)
    print("PILOT RESULTS")
    print("=" * 45)
    print("Processed conversations:", processed)
    print("Annotated messages:", total_actual)
    print("Predicted evidence messages:", total_predicted)
    print("Matched:", tp)
    print("Unmatched predictions:", fp)
    print("Missed annotations:", fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Accuracy: Not reported (no verified negative labels)")
    print("\nSaved:", csv_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
