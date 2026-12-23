import sys
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# Import our existing LLM analyzer
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grooming_analyzer import GroomingAnalyzer


# --------------------------------------------------
# 1. Locate PAN12 test files
# --------------------------------------------------

def find_file(pattern):

    matches = list(
        (PROJECT_ROOT / "dataset" / "raw" / "pan12").rglob(pattern)
    )

    if not matches:
        raise FileNotFoundError(f"File not found: {pattern}")

    return matches[0]


# --------------------------------------------------
# 2. Load PAN12 suspicious-message annotations
# --------------------------------------------------

def load_annotations(annotation_file):

    annotations = defaultdict(set)

    with open(annotation_file, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) >= 2:
                conversation_id = parts[0]
                line_id = str(parts[1])

                annotations[conversation_id].add(line_id)

    return annotations


# --------------------------------------------------
# 3. Extract a conversation from PAN12 XML
# --------------------------------------------------

def get_child_text(element, possible_names):

    for child in element:
        tag = child.tag.split("}")[-1].lower()

        if tag in possible_names:
            return child.text or ""

    return ""


def extract_conversation(element):

    conversation_id = element.attrib.get("id")

    messages = []

    for message in element.iter():

        if message.tag.split("}")[-1].lower() != "message":
            continue

        line_id = (
            message.attrib.get("line")
            or message.attrib.get("line_id")
        )

        author_id = get_child_text(
            message, {"author", "author_id"}
        )

        message_text = get_child_text(
            message, {"text", "message_text"}
        )

        time = get_child_text(
            message, {"time", "timestamp"}
        )

        if line_id is not None:

            messages.append({
                "line_id": str(line_id),
                "author_id": author_id,
                "time": time,
                "text": message_text
            })

    return {
        "conversation_id": conversation_id,
        "messages": messages
    }


# --------------------------------------------------
# 4. Evaluate selected test conversations
# --------------------------------------------------

def main():

    print("\nPAN12 LLM EVALUATION")
    print("------------------------------")

    xml_file = find_file(
        "pan12-sexual-predator-identification-test-corpus-2012-05-17.xml"
    )

    annotation_file = find_file(
        "*groundtruth*problem*2*"
    )

    print("Test XML:", xml_file.name)
    print("Annotations:", annotation_file.name)

    annotations = load_annotations(annotation_file)

    print("Annotated conversations:", len(annotations))
    print(
        "Annotated suspicious messages:",
        sum(len(lines) for lines in annotations.values())
    )

    # Start with a small pilot before full evaluation
    selected_ids = set(list(annotations.keys())[:10])

    analyzer = GroomingAnalyzer()

    predictions = {}
    processed = 0

    print("\nStarting evaluation on 10 conversations...")

    for event, element in ET.iterparse(
        xml_file, events=("end",)
    ):

        if element.tag.split("}")[-1].lower() != "conversation":
            continue

        conversation_id = element.attrib.get("id")

        if conversation_id in selected_ids:

            conversation = extract_conversation(element)

            print(
                f"\nConversation {processed + 1}/10:",
                conversation_id
            )

            result = analyzer.analyse_conversation(conversation)

            predictions[conversation_id] = set(
                map(
                    str,
                    result.get("supporting_message_lines", [])
                )
            )

            processed += 1

            print("Risk:", result["risk_level"])
            print("Evidence lines:", result["supporting_message_lines"])

        element.clear()

        if processed == len(selected_ids):
            break

    # --------------------------------------------------
    # 5. Calculate annotation agreement
    # --------------------------------------------------

    total_annotated = 0
    matched_annotations = 0
    unmatched_predictions = 0

    report_rows = []

    for conversation_id in selected_ids:

        actual = annotations[conversation_id]
        predicted = predictions.get(conversation_id, set())

        matched = actual.intersection(predicted)
        unmatched = predicted - actual

        total_annotated += len(actual)
        matched_annotations += len(matched)
        unmatched_predictions += len(unmatched)

        report_rows.append({
            "conversation_id": conversation_id,
            "annotated_messages": len(actual),
            "predicted_messages": len(predicted),
            "matched_annotations": len(matched),
            "unmatched_predictions": len(unmatched)
        })

    recall = (
        matched_annotations / total_annotated
        if total_annotated else 0
    )

    # --------------------------------------------------
    # 6. Save evaluation report
    # --------------------------------------------------

    output_file = (
        PROJECT_ROOT / "reports" / "llm_evaluation_pilot.csv"
    )

    output_file.parent.mkdir(exist_ok=True)

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=report_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\n========== EVALUATION RESULTS ==========")

    print("Conversations processed:", processed)
    print("Annotated messages:", total_annotated)
    print("Matched annotations:", matched_annotations)
    print("Unmatched predictions:", unmatched_predictions)

    print(f"Annotation recall: {recall:.4f}")
    print(f"Annotation recall (%): {recall * 100:.2f}%")

    print("\nReport saved:", output_file)

    print("========================================")


if __name__ == "__main__":
    main()