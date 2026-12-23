import json
import re
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_training_conversations.jsonl"
)

output_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

total_conversations = 0
total_messages = 0
empty_messages = 0

print("Starting PAN12 text cleaning...")

with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", encoding="utf-8") as outfile:

    for line in infile:

        conversation = json.loads(line)

        cleaned_messages = []

        for message in conversation["messages"]:

            original_text = message["text"]

            # Remove unnecessary spaces
            cleaned_text = re.sub(
                r"\s+", " ", original_text
            ).strip()

            if not cleaned_text:
                empty_messages += 1

            cleaned_message = message.copy()
            cleaned_message["text"] = cleaned_text

            cleaned_messages.append(cleaned_message)
            total_messages += 1

        cleaned_conversation = {
            "conversation_id": conversation["conversation_id"],
            "messages": cleaned_messages
        }

        outfile.write(
            json.dumps(
                cleaned_conversation,
                ensure_ascii=False
            ) + "\n"
        )

        total_conversations += 1

        if total_conversations % 10000 == 0:
            print(
                "Cleaned conversations:",
                total_conversations
            )

print("\n========== CLEANING RESULTS ==========")
print("Total conversations:", total_conversations)
print("Total messages:", total_messages)
print("Empty messages:", empty_messages)
print("Output file:", output_file)
print("======================================")

print("\nText cleaning completed!")