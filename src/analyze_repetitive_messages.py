import json
import re
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

total_messages = 0
long_messages = 0
repetitive_messages = 0

print("Analysing repetitive messages...")

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)

        for message in conversation["messages"]:

            text = message["text"]

            if not text:
                continue

            total_messages += 1

            # Detect messages longer than 1,000 characters
            if len(text) > 1000:
                long_messages += 1

            # Detect repeated character sequences
            if re.search(r"(.)\1{19,}", text):
                repetitive_messages += 1

print("\n========== REPETITION ANALYSIS ==========")
print("Total non-empty messages:", total_messages)
print("Messages longer than 1,000 characters:", long_messages)
print("Messages with repeated characters:", repetitive_messages)
print("=========================================")