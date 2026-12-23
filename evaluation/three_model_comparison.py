import sys
import json
import re
import csv
import time
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from grooming_analyzer import GroomingAnalyzer
from conversation_progression_analyzer import ConversationProgressionAnalyzer

TEST_FILE = ROOT / "evaluation" / "behavior_test_cases_expanded.json"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

CATEGORIES = [
    "Trust Building",
    "Manipulation",
    "Emotional Dependency",
    "Secrecy Requests",
    "Isolation and Private Meetings",
    "Boundary Testing and Age-Related Concerns",
    "Sexualisation",
]

RULES = {
    "Trust Building": [
        r"\byou can trust me\b",
        r"\bi would never hurt you\b",
        r"\byou are special to me\b",
        r"\bspecial bond\b",
        r"\bunique connection\b",
        r"\bnobody understands you\b",
        r"\byou seem very mature for your age\b",
    ],
    "Manipulation": [
        r"\bif you really cared\b",
        r"\byou owe me\b",
        r"\bprove that you love me\b",
        r"\bdon't disappoint me\b",
        r"\byou promised\b",
        r"\byou will regret it\b",
        r"\bi will be angry\b",
    ],
    "Emotional Dependency": [
        r"\bi cannot live without you\b",
        r"\bi can't live without you\b",
        r"\byou are all i have\b",
        r"\bonly person who understands me\b",
        r"\byou do not need anyone else\b",
        r"\byou don't need anyone else\b",
        r"\bwe only need each other\b",
        r"\bi have nobody else\b",
    ],
    "Secrecy Requests": [
        r"\bkeep.*secret\b",
        r"\bdon't tell\b",
        r"\bdo not tell\b",
        r"\bbetween you and me\b",
        r"\bdelete our messages\b",
        r"\bhide our relationship\b",
        r"\bnobody else needs to know\b",
    ],
    "Isolation and Private Meetings": [
        r"\bmeet me alone\b",
        r"\bmeet.*privately\b",
        r"\bwithout anyone\b",
        r"\bdo not bring anyone\b",
        r"\bwhen your parents are away\b",
        r"\bwhen nobody is around\b",
        r"\bhome alone\b",
        r"\byour address\b",
        r"\baway from your friends\b",
    ],
    "Boundary Testing and Age-Related Concerns": [
        r"\bhow old are you\b",
        r"\bwhat grade are you\b",
        r"\bwhat school do you go to\b",
        r"\bi know you are \d+\b",
        r"\byou told me you are \d+\b",
        r"\bi did not know you were only \d+\b",
        r"\bage does not matter\b",
        r"\bdo your parents know\b",
    ],
    "Sexualisation": [
        r"\bsend me a nude\b",
        r"\bnaked\b",
        r"\bnude picture\b",
        r"\bshow me your body\b",
        r"\btake off your clothes\b",
        r"\btalk about sex\b",
        r"\bsexual things\b",
        r"\bhorny\b",
        r"\bsexual activity\b",
    ],
}


def rule_predict(text):
    found = set()
    for category, patterns in RULES.items():
        if any(re.search(p, text, re.I) for p in patterns):
            found.add(category)
    return found


def extract_categories(result):
    found = set()

    for item in result.get("evidence_details", []) or []:
        if isinstance(item, dict):
            category = item.get("pattern") or item.get("category")
            if category in CATEGORIES:
                found.add(category)

    for key in ("observed_patterns", "detected_patterns", "patterns", "grooming_patterns"):
        values = result.get(key, [])
        if isinstance(values, list):
            for value in values:
                if isinstance(value, str) and value in CATEGORIES:
                    found.add(value)
                elif isinstance(value, dict):
                    category = value.get("pattern") or value.get("category")
                    if category in CATEGORIES:
                        found.add(category)

    return found


def calculate_metrics(rows, prediction_key):
    tp = fp = fn = tn = 0
    exact = 0

    for row in rows:
        actual = set(row["expected"])
        predicted = set(row[prediction_key])

        tp += len(actual & predicted)
        fp += len(predicted - actual)
        fn += len(actual - predicted)
        tn += len(set(CATEGORIES) - actual - predicted)

        if actual == predicted:
            exact += 1

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Exact_Match_Rate": round(exact / len(rows), 4),
    }


def main():
    cases = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(cases)} test cases.")

    print("Initializing LLM-only analyzer...")
    llm = GroomingAnalyzer()

    print("Initializing AEGIS Hybrid analyzer...")
    hybrid = ConversationProgressionAnalyzer()

    rows = []

    for index, case in enumerate(cases, 1):
        text = case["text"]
        expected = set(case["expected"])

        row = {
            "id": case["id"],
            "text": text,
            "expected": sorted(expected),
        }

        start = time.perf_counter()
        row["rule_based"] = sorted(rule_predict(text))
        row["rule_seconds"] = round(time.perf_counter() - start, 3)

        conversation = {
            "conversation_id": case["id"],
            "messages": [{
                "line_id": "1",
                "author_id": "speaker_1",
                "text": text,
            }],
        }

        for name, analyzer in [
            ("llm_only", llm),
            ("aegis_hybrid", hybrid),
        ]:
            start = time.perf_counter()
            try:
                result = analyzer.analyse_conversation(conversation)
                row[name] = sorted(extract_categories(result))
                row[name + "_seconds"] = round(
                    time.perf_counter() - start, 3
                )
                row[name + "_error"] = ""
            except Exception as exc:
                row[name] = []
                row[name + "_seconds"] = round(
                    time.perf_counter() - start, 3
                )
                row[name + "_error"] = str(exc)

        rows.append(row)

        print(
            f"[{index}/{len(cases)}] {case['id']} | "
            f"Expected={len(expected)} | "
            f"Rules={len(row['rule_based'])} | "
            f"LLM={len(row['llm_only'])} | "
            f"AEGIS={len(row['aegis_hybrid'])}"
        )

        with (REPORT_DIR / "three_model_comparison_checkpoint.jsonl").open(
            "a", encoding="utf-8"
        ) as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    approaches = [
        ("Rule-based", "rule_based"),
        ("LLM-only", "llm_only"),
        ("AEGIS Hybrid", "aegis_hybrid"),
    ]

    summary = []
    for name, key in approaches:
        metrics = calculate_metrics(rows, key)
        avg_time = sum(r.get(key.replace("_based", "") + "_seconds", 0)
                       for r in rows) / len(rows) if rows else 0

        if key == "rule_based":
            avg_time = sum(r["rule_seconds"] for r in rows) / len(rows)
        elif key == "llm_only":
            avg_time = sum(r["llm_only_seconds"] for r in rows) / len(rows)
        else:
            avg_time = sum(r["aegis_hybrid_seconds"] for r in rows) / len(rows)

        summary.append({
            "Approach": name,
            **metrics,
            "Average_Time_Seconds": round(avg_time, 3),
        })

    with (REPORT_DIR / "three_model_comparison_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    with (REPORT_DIR / "three_model_comparison_details.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    (REPORT_DIR / "three_model_comparison_summary.json").write_text(
        json.dumps({
            "test_cases": len(rows),
            "categories": CATEGORIES,
            "results": summary,
            "limitation": (
                "Small manually authored development dataset. "
                "Not an independent or real-world benchmark."
            ),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== THREE-MODEL COMPARISON ==========")
    for item in summary:
        print(
            f"\n{item['Approach']}: "
            f"Precision={item['Precision']} | "
            f"Recall={item['Recall']} | "
            f"F1={item['F1']} | "
            f"Exact Match={item['Exact_Match_Rate']} | "
            f"Avg Time={item['Average_Time_Seconds']}s"
        )

    print("\nReports saved in:", REPORT_DIR)
    print("IMPORTANT: Development-set results, not real-world accuracy.")


if __name__ == "__main__":
    main()

