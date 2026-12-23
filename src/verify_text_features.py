import json
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_text_features.jsonl"
)

total_conversations = 0
total_messages = 0

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)

        total_conversations += 1
        total_messages += len(conversation["messages"])

        if total_conversations == 1:

            print("Sample conversation ID:")
            print(conversation["conversation_id"])

            print("\nSample message features:")
            print(
                json.dumps(
                    conversation["messages"][0],
                    indent=4
                )
            )

print("\n========== FEATURE VERIFICATION ==========")
print("Total conversations:", total_conversations)
print("Total messages:", total_messages)
print("==========================================")