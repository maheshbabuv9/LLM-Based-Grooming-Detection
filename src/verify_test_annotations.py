import xml.etree.ElementTree as ET
from pathlib import Path

# Locate test XML
xml_path = next(
    Path("dataset/raw/pan12/test").rglob("*.xml")
)

# Load suspicious message annotations
groundtruth_file = next(
    Path("dataset/raw/pan12/test").rglob(
        "*groundtruth-problem2.txt"
    )
)

annotations = {}

with open(groundtruth_file, encoding="utf-8") as file:
    for line in file:
        parts = line.split()

        if len(parts) == 2:
            conversation_id, line_id = parts
            annotations.setdefault(conversation_id, set()).add(line_id)

# Verify annotations against XML
matched_messages = 0
matched_conversations = 0
total_annotations = sum(len(v) for v in annotations.values())

print("Checking test annotations...")

for event, conversation in ET.iterparse(
    xml_path, events=("end",)
):

    if conversation.tag == "conversation":

        conversation_id = conversation.get("id")

        if conversation_id in annotations:
            matched_conversations += 1

            for message in conversation.findall("message"):
                line_id = message.get("line")

                if line_id in annotations[conversation_id]:
                    matched_messages += 1

        conversation.clear()

print("\n========== ANNOTATION VERIFICATION ==========")
print("Total annotations:", total_annotations)
print("Matched conversations:", matched_conversations)
print("Matched suspicious messages:", matched_messages)
print("Unmatched annotations:", total_annotations - matched_messages)
print("=============================================")
import csv

output_path = Path("reports/test_annotation_verification.csv")

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])
    writer.writerow(["Total annotations", total_annotations])
    writer.writerow(["Matched conversations", matched_conversations])
    writer.writerow(["Matched messages", matched_messages])
    writer.writerow(["Unmatched annotations",
                     total_annotations - matched_messages])

print("\nVerification report saved to:", output_path)