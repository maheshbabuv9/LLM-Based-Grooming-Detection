import json
import sys
import time
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.grooming_analyzer_fast_v4 import FastGroomingAnalyzerV4

TEST_PATH = ROOT / "evaluation" / "behavior_test_cases_expanded.json"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

def main():
    cases = json.loads(TEST_PATH.read_text(encoding="utf-8"))
    analyzer = FastGroomingAnalyzerV4()

    category_counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    rows = []
    started_all = time.time()
    total_llm_calls = 0
    escalated = 0

    for index, case in enumerate(cases, 1):
        conversation = {
            "conversation_id": str(case["id"]),
            "messages": [{
                "line_id": str(case["id"]),
                "author_id": "Test",
                "text": case["text"],
            }],
        }

        print(f"\n[{index}/{len(cases)}] {case['id']}: {case['text'][:90]}", flush=True)
        start = time.time()
        try:
            result = analyzer.analyse_conversation(conversation)
            elapsed = time.time() - start
            predicted = set(result.get("observed_patterns", []))
            expected = set(case.get("expected", []))
            total_llm_calls += int(result.get("llm_calls", 0))
            escalated += int(result.get("llm_calls", 0) > 0)

            for category in expected | predicted:
                if category in expected and category in predicted:
                    category_counts[category]["tp"] += 1
                elif category in predicted and category not in expected:
                    category_counts[category]["fp"] += 1
                elif category in expected and category not in predicted:
                    category_counts[category]["fn"] += 1

            rows.append({
                "id": case["id"],
                "expected": sorted(expected),
                "predicted": sorted(predicted),
                "correct_exact_match": expected == predicted,
                "prefilter_status": result.get("prefilter_status"),
                "llm_calls": result.get("llm_calls", 0),
                "risk_level": result.get("risk_level"),
                "risk_score": result.get("risk_score"),
                "seconds": round(elapsed, 2),
                "error": "",
            })
            print(f"  expected={sorted(expected)}")
            print(f"  predicted={sorted(predicted)} | {elapsed:.1f}s | calls={result.get('llm_calls', 0)}", flush=True)
        except Exception as exc:
            elapsed = time.time() - start
            rows.append({
                "id": case["id"], "expected": sorted(case.get("expected", [])),
                "predicted": [], "correct_exact_match": False,
                "prefilter_status": "error", "llm_calls": 0,
                "risk_level": "", "risk_score": "",
                "seconds": round(elapsed, 2), "error": repr(exc),
            })
            print(f"  ERROR: {exc}", flush=True)

        # Checkpoint after each test so progress is not lost if interrupted.
        (REPORT_DIR / "fast_behavior_v4_results.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )

    metrics = {}
    total_tp = total_fp = total_fn = 0
    for category, counts in sorted(category_counts.items()):
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[category] = {
            **counts, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    summary = {
        "cases": len(cases),
        "exact_match_cases": sum(r["correct_exact_match"] for r in rows),
        "exact_match_rate": round(sum(r["correct_exact_match"] for r in rows) / len(rows), 4) if rows else 0,
        "escalated_cases": escalated,
        "llm_calls": total_llm_calls,
        "elapsed_seconds": round(time.time() - started_all, 2),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "category_metrics": metrics,
        "warning": "Small manually authored development set; results are not a real-world accuracy estimate or independent benchmark."
    }
    (REPORT_DIR / "fast_behavior_v4_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n========== FAST BEHAVIOUR EVALUATION ==========")
    print(json.dumps(summary, indent=2))
    print("Saved: reports/fast_behavior_v4_results.json")
    print("Saved: reports/fast_behavior_v4_summary.json")

if __name__ == "__main__":
    main()


