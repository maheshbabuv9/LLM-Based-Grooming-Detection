import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

xml_path = next(
    Path("dataset/raw/pan12/test").rglob(
        "pan12-sexual-predator-identification-test-corpus-2012-05-17.xml"
    )
)

audit = pd.read_csv("reports/pan12_problem2_message_audit.csv")

missed = audit[
    (audit["is_positive_ground_truth_annotation"] == 1) &
    (audit["llm_predicted"] == 0)
]

targets = {}

for _, row in missed.iterrows():
    cid = str(row["conversation_id"])
    targets.setdefault(cid, set()).add(int(row["line_id"]))


def tag_name(element):
    return element.tag.split("}")[-1]


print("\nMISSED ANNOTATIONS WITH ORIGINAL PAN12 CONTEXT")
print("=" * 85)

found = 0

for event, conversation in ET.iterparse(xml_path, events=("end",)):

    if tag_name(conversation) != "conversation":
        continue

    cid = conversation.attrib.get("id", "")

    if cid in targets:

        messages = [
            element for element in conversation.iter()
            if tag_name(element) == "message"
        ]

        for index, message in enumerate(messages):

            line_id = message.attrib.get("line") or message.attrib.get("id")

            try:
                line_number = int(line_id)
            except (ValueError, TypeError):
                continue

            if line_number not in targets[cid]:
                continue

            found += 1

            print(f"\nConversation: {cid}")
            print(f"ANNOTATED LINE: {line_number}")
            print("-" * 85)

            start = max(0, index - 3)
            end = min(len(messages), index + 4)

            for j in range(start, end):

                msg = messages[j]
                msg_line = msg.attrib.get("line") or msg.attrib.get("id")

                text = " ".join("".join(msg.itertext()).split())

                marker = ">>> " if j == index else "    "

                print(f"{marker}Line {msg_line}: {text}")

        del targets[cid]

    conversation.clear()

    if not targets:
        break

print("\n" + "=" * 85)
print(f"Annotated messages inspected: {found}")
print(f"Target conversations not found: {len(targets)}")
print("Inspection completed.")