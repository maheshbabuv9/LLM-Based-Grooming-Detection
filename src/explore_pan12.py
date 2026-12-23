import csv
import xml.etree.ElementTree as ET
from pathlib import Path

# Find training XML
xml_path = next(
    Path("dataset/raw/pan12/training").rglob("*.xml")
)

# Load training predator IDs
predator_file = next(
    Path("dataset/raw/pan12/training").rglob("*predators*.txt")
)

predator_ids = {
    line.strip()
    for line in predator_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
}

# Dataset statistics
total_conversations = 0
total_messages = 0
unique_authors = set()
predator_messages = 0
conversations_with_predators = 0

print("Starting PAN12 training dataset exploration...")

for event, conversation in ET.iterparse(
    xml_path, events=("end",)
):

    if conversation.tag == "conversation":

        total_conversations += 1
        has_predator = False

        for message in conversation.findall("message"):

            total_messages += 1

            author = message.findtext("author", default="").strip()

            if author:
                unique_authors.add(author)

            if author in predator_ids:
                predator_messages += 1
                has_predator = True

        if has_predator:
            conversations_with_predators += 1

        conversation.clear()

print("\n========== PAN12 TRAINING STATISTICS ==========")
print("Total conversations:", total_conversations)
print("Total messages:", total_messages)
print("Unique authors:", len(unique_authors))
print("Training predator IDs:", len(predator_ids))
print("Messages by listed predator authors:", predator_messages)
print("Conversations containing listed predator authors:",
      conversations_with_predators)
print("===============================================")
# Save statistics to CSV
output_path = Path("reports/pan12_training_statistics.csv")

statistics = [
    ["Metric", "Value"],
    ["Total conversations", total_conversations],
    ["Total messages", total_messages],
    ["Unique authors", len(unique_authors)],
    ["Training predator IDs", len(predator_ids)],
    ["Messages by listed predator authors", predator_messages],
    ["Conversations containing listed predator authors",
     conversations_with_predators]
]

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerows(statistics)

print("\nStatistics saved to:", output_path)