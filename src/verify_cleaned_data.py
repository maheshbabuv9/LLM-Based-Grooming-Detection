import json
from pathlib import Path

file_path = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

total_conversations = 0
total_messages = 0
empty_messages = 0

print("Verifying cleaned dataset...")

with open(file_path, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)

        total_conversations += 1

        for message in conversation["messages"]:

            total_messages += 1

            if not message["text"]:
                empty_messages += 1

print("\n========== CLEANED DATA VERIFICATION ==========")
print("Total conversations:", total_conversations)
print("Total messages:", total_messages)
print("Empty messages:", empty_messages)
print("Non-empty messages:", total_messages - empty_messages)
print("================================================")