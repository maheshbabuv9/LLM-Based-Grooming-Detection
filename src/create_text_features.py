import json
import re
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

output_file = Path(
    "dataset/processed/pan12_text_features.jsonl"
)

total_messages = 0
long_messages = 0
repetitive_messages = 0

print("Creating text-quality features...")

with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", encoding="utf-8") as outfile:

    for line in infile:

        conversation = json.loads(line)

        feature_messages = []

        for message in conversation["messages"]:

            text = message["text"]

            is_long = len(text) > 1000

            has_repetition = bool(
                re.search(r"(.)\1{19,}", text)
            )

            features = {
                "line_id": message["line_id"],
                "author_id": message["author_id"],
                "text": text,
                "character_count": len(text),
                "word_count": len(text.split()),
                "is_empty": len(text) == 0,
                "is_long": is_long,
                "has_repetition": has_repetition,
                "author_is_listed_predator":
                    message["author_is_listed_predator"]
            }

            feature_messages.append(features)

            total_messages += 1

            if is_long:
                long_messages += 1

            if has_repetition:
                repetitive_messages += 1

        result = {
            "conversation_id": conversation["conversation_id"],
            "messages": feature_messages
        }

        outfile.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

print("\n========== FEATURE EXTRACTION RESULTS ==========")
print("Total messages:", total_messages)
print("Long messages:", long_messages)
print("Repetitive messages:", repetitive_messages)
print("Output:", output_file)
print("================================================")