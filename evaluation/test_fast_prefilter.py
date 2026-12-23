import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.grooming_analyzer_fast import FastGroomingAnalyzer

TEST_PATH = ROOT / "evaluation" / "behavior_test_cases_expanded.json"

def main():
    cases = json.loads(TEST_PATH.read_text(encoding="utf-8"))
    analyzer = FastGroomingAnalyzer()
    missed = []
    escalated_benign = []
    positive_total = 0
    positive_escalated = 0

    for case in cases:
        message = {
            "line_id": str(case["id"]),
            "sender": "Test",
            "text": case["text"],
        }
        hit = analyzer._is_prefilter_candidate(message)
        expected = case.get("expected", [])
        if expected:
            positive_total += 1
            if hit:
                positive_escalated += 1
            else:
                missed.append((case["id"], expected, case["text"]))
        elif hit:
            escalated_benign.append((case["id"], case["text"]))

    recall = positive_escalated / positive_total if positive_total else 0
    print("\n========== FAST PRE-FILTER COVERAGE ==========")
    print(f"Total cases: {len(cases)}")
    print(f"Positive cases: {positive_total}")
    print(f"Positive cases escalated: {positive_escalated}")
    print(f"Positive cases missed: {len(missed)}")
    print(f"Pre-filter positive recall: {recall:.1%}")
    print(f"Benign cases escalated: {len(escalated_benign)}")
    if missed:
        print("\nMISSED POSITIVE CASES:")
        for cid, expected, text in missed:
            print(f"- {cid} | expected={expected} | {text}")
    if escalated_benign:
        print("\nBENIGN CASES ESCALATED (not automatically false positives):")
        for cid, text in escalated_benign:
            print(f"- {cid} | {text}")
    print("\nNote: this measures only pre-filter routing, not grooming detection accuracy.")
    print("==============================================")

if __name__ == "__main__":
    main()
