import json
import xml.etree.ElementTree as ET
from pathlib import Path

# Locate training XML
xml_path = next(
    Path("dataset/raw/pan12/training").rglob("*.xml")
)

# Locate predator ID file
predator_file = next(
    Path("dataset/raw/pan12/training").rglob("*predators*.txt")
)

# Load author-level predator annotations
predator_ids = {
    line.strip()
    for line in predator_file.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
}

# Output file
output_dir = Path("dataset/processed")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "pan12_training_conversations.jsonl"

total_conversations = 0
total_messages = 0

print("Starting PAN12 preprocessing...")
print("Reading:", xml_path)

# Process XML one conversation at a time
with open(output_file, "w", encoding="utf-8") as outfile:

    for event, conversation in ET.iterparse(
        xml_path, events=("end",)
    ):

        if conversation.tag != "conversation":
            continue

        conversation_id = conversation.get("id")
        messages = []

        for message in conversation.findall("message"):

            author_id = message.findtext(
                "author", default=""
            ).strip()

            message_data = {
                "line_id": message.get("line"),
                "author_id": author_id,
                "time": message.findtext("time", default="").strip(),
                "text": message.findtext("text", default="").strip(),

                # Author-level annotation only
                "author_is_listed_predator": (
                    author_id in predator_ids
                )
            }

            messages.append(message_data)
            total_messages += 1

        conversation_data = {
            "conversation_id": conversation_id,
            "messages": messages
        }

        outfile.write(
            json.dumps(conversation_data, ensure_ascii=False)
            + "\n"
        )

        total_conversations += 1

        conversation.clear()

        if total_conversations % 10000 == 0:
            print(
                "Processed conversations:",
                total_conversations
            )

print("\n========== PREPROCESSING RESULTS ==========")
print("Total conversations:", total_conversations)
print("Total messages:", total_messages)
print("Output file:", output_file)
print("Output size (MB):", round(
    output_file.stat().st_size / (1024 * 1024), 2
))
print("===========================================")

print("\nPAN12 preprocessing completed successfully!")