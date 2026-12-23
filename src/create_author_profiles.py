import json
import csv
from collections import defaultdict
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

predator_file = next(
    Path("dataset/raw/pan12/training").rglob("*predators*.txt")
)

output_file = Path(
    "dataset/processed/pan12_author_profiles.csv"
)

# Load known predator author IDs
predator_ids = {
    x.strip()
    for x in predator_file.read_text(encoding="utf-8").splitlines()
    if x.strip()
}

# Store author statistics
authors = defaultdict(lambda: {
    "messages": 0,
    "conversations": set(),
    "total_characters": 0,
    "total_words": 0,
    "long_messages": 0,
    "repetitive_messages": 0
})

import re

print("Creating author profiles...")

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)
        conversation_id = conversation["conversation_id"]

        for message in conversation["messages"]:

            author_id = message["author_id"]

            if not author_id:
                continue

            text = message["text"]
            stats = authors[author_id]

            stats["messages"] += 1
            stats["conversations"].add(conversation_id)
            stats["total_characters"] += len(text)
            stats["total_words"] += len(text.split())

            if len(text) > 1000:
                stats["long_messages"] += 1

            if re.search(r"(.)\1{19,}", text):
                stats["repetitive_messages"] += 1

# Save author profiles
with open(output_file, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "author_id",
        "message_count",
        "conversation_count",
        "total_characters",
        "average_message_length",
        "total_words",
        "long_message_count",
        "repetitive_message_count",
        "is_listed_predator"
    ])

    for author_id, stats in authors.items():

        average_length = (
            stats["total_characters"] / stats["messages"]
        )

        writer.writerow([
            author_id,
            stats["messages"],
            len(stats["conversations"]),
            stats["total_characters"],
            round(average_length, 2),
            stats["total_words"],
            stats["long_messages"],
            stats["repetitive_messages"],
            int(author_id in predator_ids)
        ])

print("\n========== AUTHOR PROFILE RESULTS ==========")
print("Total authors:", len(authors))
print("Known predator authors:", len(predator_ids))
print("Unlabelled authors:", len(authors) - len(predator_ids))
print("Output:", output_file)
print("============================================")