import json
from collections import defaultdict
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

author_stats = defaultdict(lambda: {
    "messages": 0,
    "conversations": set(),
    "characters": 0
})

print("Analysing author activity...")

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)
        conversation_id = conversation["conversation_id"]

        for message in conversation["messages"]:

            author_id = message["author_id"]

            if not author_id:
                continue

            author_stats[author_id]["messages"] += 1

            author_stats[author_id]["conversations"].add(
                conversation_id
            )

            author_stats[author_id]["characters"] += len(
                message["text"]
            )

# Calculate statistics
total_authors = len(author_stats)

authors_by_messages = sorted(
    author_stats.items(),
    key=lambda item: item[1]["messages"],
    reverse=True
)

print("\n========== AUTHOR ACTIVITY ANALYSIS ==========")
print("Total unique authors:", total_authors)

print("\nTop 10 authors by message count:")

for author_id, stats in authors_by_messages[:10]:

    print(
        "Author:", author_id,
        "| Messages:", stats["messages"],
        "| Conversations:", len(stats["conversations"]),
        "| Characters:", stats["characters"]
    )

print("===============================================")