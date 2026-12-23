import json
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

longest_messages = []

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:
        conversation = json.loads(line)

        for message in conversation["messages"]:

            text = message["text"]

            longest_messages.append({
                "conversation_id": conversation["conversation_id"],
                "line_id": message["line_id"],
                "author_id": message["author_id"],
                "length": len(text),
                "text_preview": text[:150]
            })

longest_messages.sort(
    key=lambda x: x["length"],
    reverse=True
)

print("\n========== FIVE LONGEST MESSAGES ==========")

for item in longest_messages[:5]:

    print("\nConversation:", item["conversation_id"])
    print("Line:", item["line_id"])
    print("Author:", item["author_id"])
    print("Length:", item["length"])
    print("Preview:", item["text_preview"])

print("\n===========================================")