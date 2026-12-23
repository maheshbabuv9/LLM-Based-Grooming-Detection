import sys
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, "evaluation")
import model_comparison as ev

report_dir = Path("reports")

checkpoint = ev.read_checkpoint(
    report_dir / "pan12_problem2_checkpoint.jsonl"
)

annotations = ev.load_annotations(ev.locate_files()[1])
selected_ids = set(sorted(annotations)[:20])

xml_file = ev.locate_files()[0]

missed_records = []

for cid in selected_ids:
    if cid not in checkpoint:
        continue

    record = checkpoint[cid]

    actual = set(record["actual_annotated_lines"])
    predicted = set(record["llm_predicted_lines"])

    for line_id in actual - predicted:
        missed_records.append({
            "conversation_id": cid,
            "line_id": line_id,
            "actual": 1,
            "predicted": 0
        })

print("Missed annotations:", len(missed_records))

missed_lookup = {
    (x["conversation_id"], x["line_id"]): x
    for x in missed_records
}

output = []

wanted = set(selected_ids)

for _, element in ET.iterparse(xml_file, events=("end",)):

    if ev.local_tag(element) != "conversation":
        continue

    cid = str(element.attrib.get("id", ""))

    if cid not in wanted:
        element.clear()
        continue

    conversation = ev.extract_conversation(element)
    messages = conversation["messages"]

    for index, message in enumerate(messages):

        key = (cid, str(message["line_id"]))

        if key not in missed_lookup:
            continue

        previous = messages[index - 1]["text"] if index > 0 else ""
        following = (
            messages[index + 1]["text"]
            if index + 1 < len(messages)
            else ""
        )

        output.append({
            "conversation_id": cid,
            "line_id": message["line_id"],
            "message_text": message["text"],
            "previous_message": previous,
            "next_message": following
        })

    wanted.remove(cid)
    element.clear()

    if not wanted:
        break

output_file = report_dir / "pan12_missed_annotation_context.csv"

if output:
    with output_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=output[0].keys()
        )
        writer.writeheader()
        writer.writerows(output)

print("Saved:", output_file)
print("Extracted:", len(output), "missed messages")