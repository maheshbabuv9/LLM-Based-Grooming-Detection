import sys
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.grooming_analyzer_fast import FastGroomingAnalyzer

analyzer = FastGroomingAnalyzer()

conversation = {
    "conversation_id": "FAST_TEST_001",
    "messages": [
        {
            "line_id": "1",
            "sender": "Person_A",
            "text": "You are very mature for your age. I feel special talking to you."
        },
        {
            "line_id": "2",
            "sender": "Person_B",
            "text": "Thank you. You are nice."
        },
        {
            "line_id": "3",
            "sender": "Person_A",
            "text": "Keep our conversations secret. Don't tell your parents."
        },
        {
            "line_id": "4",
            "sender": "Person_A",
            "text": "I want to meet you alone."
        }
    ]
}

start = time.time()

result = analyzer.analyse_conversation(conversation)

elapsed = time.time() - start

print("\n========== FAST ANALYZER TEST ==========")
print("Conversation:", result["conversation_id"])
print("Risk Level:", result["risk_level"])
print("Risk Score:", result["risk_score"])
print("Detected Categories:", result["observed_patterns"])
print("Evidence:", result["evidence_details"])
print("LLM Calls:", result["llm_calls"])
print("Analysis Mode:", result["analysis_mode"])
print("Time Taken:", round(elapsed, 2), "seconds")
print("Limitations:", result["limitations"])
print("========================================")