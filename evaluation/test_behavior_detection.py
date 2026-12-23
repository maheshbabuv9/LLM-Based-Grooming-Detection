"""
Behaviour-category evaluation for the LLM Grooming Detection project.

Run from the project root:
    python evaluation/test_behavior_detection.py

This is a development test, not an independent benchmark.
"""
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from grooming_analyzer import GroomingAnalyzer

TEST_PATH = PROJECT_ROOT / "evaluation" / "behavior_test_cases.json"
REPORT_DIR = PROJECT_ROOT / "reports"

CATEGORIES = [
    "Trust Building",
    "Manipulation",
    "Emotional Dependency",
    "Secrecy Requests",
    "Sexualisation",
    "Isolation and Private Meetings",
    "Boundary Testing and Age-Related Concerns",
]


def divide(a, b):
    return a / b if b else 0.0


def main():
    with TEST_PATH.open("r", encoding="utf-8") as f:
        cases = json.load(f)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Test JSON must contain a non-empty list.")

    for case in cases:
        if not {"id", "text", "expected"}.issubset(case):
            raise ValueError("Each case needs id, text, expected.")
        unknown = set(case["expected"]) - set(CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown categories in test {case['id']}: {unknown}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    analyzer = GroomingAnalyzer()
    counts = {c: {"TP": 0, "FP": 0, "FN": 0, "TN": 0} for c in CATEGORIES}
    rows = []

    print("\nBEHAVIOURAL CATEGORY EVALUATION")
    print("=" * 68)
    print(f"Test cases: {len(cases)} | Model: {analyzer.model}")
    print("Each case is analysed as a separate one-message conversation.\n")

    for i, case in enumerate(cases, 1):
        expected = set(case["expected"])
        conversation = {
            "conversation_id": f"behavior_test_{case['id']}",
            "messages": [{
                "line_id": "1",
                "author_id": "speaker_1",
                "time": "",
                "text": case["text"],
            }],
        }
        start = time.time()
        result = analyzer.analyse_conversation(conversation)
        seconds = time.time() - start
        predicted = set(result.get("observed_patterns", [])) & set(CATEGORIES)

        for category in CATEGORIES:
            actual = category in expected
            guess = category in predicted
            if actual and guess:
                counts[category]["TP"] += 1
            elif guess:
                counts[category]["FP"] += 1
            elif actual:
                counts[category]["FN"] += 1
            else:
                counts[category]["TN"] += 1

        rows.append({
            "test_id": case["id"],
            "text": case["text"],
            "expected_categories": "; ".join(sorted(expected)),
            "predicted_categories": "; ".join(sorted(predicted)),
            "matched_categories": "; ".join(sorted(expected & predicted)),
            "missed_categories": "; ".join(sorted(expected - predicted)),
            "additional_predictions": "; ".join(sorted(predicted - expected)),
            "risk_level": result.get("risk_level", ""),
            "risk_score_heuristic": result.get("risk_score", ""),
            "confidence": result.get("confidence", ""),
            "seconds": round(seconds, 2),
            "evidence": json.dumps(result.get("evidence_details", []), ensure_ascii=False),
        })
        print(
            f"[{i}/{len(cases)}] Test {case['id']}: "
            f"matched={len(expected & predicted)}, "
            f"missed={len(expected - predicted)}, "
            f"extra={len(predicted - expected)}, {seconds:.1f}s"
        )

    metric_rows = []
    macro_p, macro_r, macro_f = [], [], []
    total_tp = total_fp = total_fn = 0

    for category, v in counts.items():
        tp, fp, fn = v["TP"], v["FP"], v["FN"]
        p = divide(tp, tp + fp)
        r = divide(tp, tp + fn)
        f1 = divide(2 * p * r, p + r)
        represented = (tp + fn) > 0
        if represented:
            macro_p.append(p)
            macro_r.append(r)
            macro_f.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        metric_rows.append({
            "category": category, **v,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "present_in_test_labels": represented,
        })

    micro_p = divide(total_tp, total_tp + total_fp)
    micro_r = divide(total_tp, total_tp + total_fn)
    micro_f = divide(2 * micro_p * micro_r, micro_p + micro_r)

    summary = {
        "test_case_count": len(cases),
        "model": analyzer.model,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f, 4),
        "macro_precision_over_represented_categories": round(divide(sum(macro_p), len(macro_p)), 4),
        "macro_recall_over_represented_categories": round(divide(sum(macro_r), len(macro_r)), 4),
        "macro_f1_over_represented_categories": round(divide(sum(macro_f), len(macro_f)), 4),
        "category_metrics": metric_rows,
        "limitations": [
            "Small hand-authored development set; not an independent benchmark.",
            "Test examples may overlap with rules used during development.",
            "Single-message tests do not fully evaluate multi-message context.",
            "Do not present these metrics as generalisable real-world accuracy.",
        ],
    }

    outputs = [
        (REPORT_DIR / "behavior_test_case_results.csv", rows),
        (REPORT_DIR / "behavior_category_metrics.csv", metric_rows),
    ]
    for path, data in outputs:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    summary_path = REPORT_DIR / "behavior_test_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nCATEGORY METRICS")
    for m in metric_rows:
        print(f"{m['category']}: P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f} "
              f"(TP={m['TP']}, FP={m['FP']}, FN={m['FN']})")
    print(f"\nMICRO: precision={micro_p:.3f}, recall={micro_r:.3f}, F1={micro_f:.3f}")
    print("\nReports saved:")
    for path, _ in outputs:
        print(path)
    print(summary_path)
    print("\nReminder: development-set results are not validated real-world accuracy.")


if __name__ == "__main__":
    main()
