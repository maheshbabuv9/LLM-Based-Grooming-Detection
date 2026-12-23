import json
from pathlib import Path

file_path = Path(
    "dataset/processed/pan12_training_conversations.jsonl"
)

total_conversations = 0
total_messages = 0

print("Verifying processed dataset...\n")

with open(file_path, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)

        total_conversations += 1
        total_messages += len(conversation["messages"])

        # Display the first conversation only
        if total_conversations == 1:

            print("Sample Conversation ID:")
            print(conversation["conversation_id"])

            print("\nFirst 3 Messages:")

            for message in conversation["messages"][:3]:
                print(message)

print("\n========== VERIFICATION RESULTS ==========")
print("Total conversations:", total_conversations)
print("Total messages:", total_messages)
print("JSONL file valid: Yes")
print("==========================================")