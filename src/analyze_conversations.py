import json
import statistics
from pathlib import Path

input_file = Path(
    "dataset/processed/pan12_cleaned_conversations.jsonl"
)

conversation_lengths = []
message_lengths = []

total_conversations = 0
total_messages = 0
single_message_conversations = 0

print("Analysing PAN12 conversations...")

with open(input_file, "r", encoding="utf-8") as file:

    for line in file:

        conversation = json.loads(line)

        total_conversations += 1

        messages = conversation["messages"]
        message_count = len(messages)

        conversation_lengths.append(message_count)

        if message_count == 1:
            single_message_conversations += 1

        for message in messages:

            text = message["text"]

            total_messages += 1

            if text:
                message_lengths.append(len(text))

print("\n========== CONVERSATION ANALYSIS ==========")

print("Total conversations:", total_conversations)
print("Total messages:", total_messages)

print(
    "Average messages per conversation:",
    round(statistics.mean(conversation_lengths), 2)
)

print(
    "Longest conversation (messages):",
    max(conversation_lengths)
)

print(
    "Shortest conversation (messages):",
    min(conversation_lengths)
)

print(
    "Single-message conversations:",
    single_message_conversations
)

print(
    "Average message length (characters):",
    round(statistics.mean(message_lengths), 2)
)

print(
    "Longest message (characters):",
    max(message_lengths)
)

print("==========================================")