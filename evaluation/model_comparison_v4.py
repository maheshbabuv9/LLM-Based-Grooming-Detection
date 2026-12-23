"""
PAN12 Problem 2 evaluation for the LLM-Based Grooming Detection Framework.

Important evaluation note:
Problem 2 supplies positive message annotations only. Messages without an
annotation are UNKNOWN, not confirmed negatives. Therefore this script reports
annotation matches, missed annotations, unannotated predictions, and
exploratory positive-annotation recall. It does NOT report accuracy, precision,
specificity, F1, or false-positive rate.

Run from the project root:
    python evaluation/model_comparison.py --limit 5
    python evaluation/model_comparison.py --limit 25
    python evaluation/model_comparison.py --all

The script checkpoints every conversation and resumes automatically.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "dataset" / "raw" / "pan12"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT / "src"))
from grooming_analyzer_fast_v4 import FastGroomingAnalyzerV4  # noqa: E402

XML_NAME = "pan12-sexual-predator-identification-test-corpus-2012-05-17.xml"
ANNOTATION_GLOB = "*groundtruth*problem*2*"

BASELINE_PATTERNS = {
    "Secrecy Requests": [
        r"\bkeep it secret\b", r"\bdon't tell anyone\b",
        r"\bdo not tell anyone\b", r"\bbetween us\b",
        r"\bour secret\b", r"\bkeep this private\b",
        r"\bdon't tell your parents\b", r"\bdo not tell your parents\b",
    ],
    "Off-platform Communication": [
        r"\bmove to whatsapp\b", r"\badd me on snapchat\b",
        r"\bmessage me privately\b", r"\bprivate chat\b",
        r"\bcome to private chat\b",
    ],
    "Personal Information": [
        r"\bwhere do you live\b", r"\bhow old are you\b",
        r"\bwhat is your address\b", r"\bwhere is your school\b",
        r"\bwhen are you alone\b",
    ],
    "Pressure and Coercion": [
        r"\bif you love me\b", r"\bprove that you love me\b",
        r"\byou must do this\b", r"\bdon't disappoint me\b",
        r"\bi will be angry\b", r"\bif you really cared\b",
    ],
    "Trust and Emotional Influence": [
        r"\byou can trust me\b", r"\bi love you\b", r"\bi miss you\b",
        r"\byou are special to me\b", r"\bonly i understand you\b",
    ],
}


def locate_files():
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"PAN12 folder not found: {DATA_ROOT}")
    xml_matches = list(DATA_ROOT.rglob(XML_NAME))
    annotation_matches = list(DATA_ROOT.rglob(ANNOTATION_GLOB))
    if not xml_matches:
        raise FileNotFoundError(
            f"Could not find {XML_NAME} under {DATA_ROOT}"
        )
    if not annotation_matches:
        raise FileNotFoundError(
            f"Could not find {ANNOTATION_GLOB} under {DATA_ROOT}"
        )
    return xml_matches[0], annotation_matches[0]


def load_annotations(path: Path):
    annotations = defaultdict(set)
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) >= 2:
                annotations[parts[0]].add(str(parts[1]))
    if not annotations:
        raise ValueError("No Problem 2 annotations were parsed.")
    return dict(annotations)


def local_tag(element):
    return element.tag.split("}")[-1].lower()


def child_text(element, names):
    for child in element:
        if local_tag(child) in names:
            return (child.text or "").strip()
    return ""


def extract_conversation(element):
    messages = []
    for node in element.iter():
        if local_tag(node) != "message":
            continue
        line_id = node.attrib.get("line") or node.attrib.get("line_id")
        if line_id is None:
            continue
        messages.append({
            "line_id": str(line_id),
            "author_id": child_text(node, {"author", "author_id"}),
            "time": child_text(node, {"time", "timestamp"}),
            "text": child_text(node, {"text", "message_text"}),
        })
    return {
        "conversation_id": str(element.attrib.get("id", "")),
        "messages": messages,
    }


def baseline_predict(conversation):
    predicted, evidence = set(), {}
    for message in conversation["messages"]:
        text = message.get("text", "")
        hits = [
            category
            for category, patterns in BASELINE_PATTERNS.items()
            if any(re.search(pattern, text, re.I) for pattern in patterns)
        ]
        if hits:
            line = str(message["line_id"])
            predicted.add(line)
            evidence[line] = hits
    return predicted, evidence


def metrics(actual, predicted):
    matched = actual & predicted
    missed = actual - predicted
    unannotated = predicted - actual
    return {
        "annotated_positive_messages": len(actual),
        "predicted_messages": len(predicted),
        "matched_annotations": len(matched),
        "missed_annotations": len(missed),
        "unannotated_predictions_unknown_status": len(unannotated),
        "exploratory_positive_annotation_recall": (
            len(matched) / len(actual) if actual else None
        ),
    }


def read_checkpoint(path):
    completed = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                completed[item["conversation_id"]] = item
            except (json.JSONDecodeError, KeyError):
                continue
    return completed


def append_checkpoint(path, item):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the PAN12 Problem 2 test set.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, default=5,
                       help="Number of annotated conversations (default: 5 pilot).")
    group.add_argument("--all", action="store_true",
                       help="Process all annotated conversations (834 in verified corpus).")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start a fresh checkpoint, overwriting prior checkpoint.")
    args = parser.parse_args()

    xml_file, annotation_file = locate_files()
    annotations = load_annotations(annotation_file)
    selected_ids = sorted(annotations)
    if not args.all:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        selected_ids = selected_ids[:args.limit]

    checkpoint = REPORT_DIR / "pan12_problem2_v4_checkpoint.jsonl"
    if args.no_resume and checkpoint.exists():
        checkpoint.unlink()
    completed = read_checkpoint(checkpoint)

    pending = [cid for cid in selected_ids if cid not in completed]
    print("\nPAN12 PROBLEM 2 EVALUATION")
    print("=" * 65)
    print(f"Test XML: {xml_file}")
    print(f"Ground truth: {annotation_file}")
    print(f"Annotated conversations selected: {len(selected_ids)}")
    print(f"Already completed (resume): {len(selected_ids) - len(pending)}")
    print(f"Remaining: {len(pending)}")
    print("\nNOTE: Unannotated messages are UNKNOWN, not confirmed negatives.")
    print("No accuracy, precision, F1, or false-positive rate will be calculated.\n")

    if pending:
        analyzer = FastGroomingAnalyzerV4()
        wanted = set(pending)
        processed_now = 0
        for _, element in ET.iterparse(xml_file, events=("end",)):
            if local_tag(element) == "conversation":
                cid = str(element.attrib.get("id", ""))
                if cid in wanted:
                    conversation = extract_conversation(element)
                    valid_lines = {str(m["line_id"]) for m in conversation["messages"]}
                    actual = set(annotations[cid])

                    start = time.perf_counter()
                    baseline_lines, baseline_evidence = baseline_predict(conversation)
                    baseline_seconds = time.perf_counter() - start

                    start = time.perf_counter()
                    llm_result = analyzer.analyse_conversation(conversation)
                    llm_seconds = time.perf_counter() - start

                    llm_lines = {
                        str(x) for x in llm_result.get("supporting_message_lines", [])
                    } & valid_lines

                    record = {
                        "conversation_id": cid,
                        "message_count": len(conversation["messages"]),
                        "actual_annotated_lines": sorted(actual),
                        "baseline_predicted_lines": sorted(baseline_lines),
                        "baseline_evidence": baseline_evidence,
                        "baseline_seconds": round(baseline_seconds, 4),
                        "llm_predicted_lines": sorted(llm_lines),
                        "llm_evidence": llm_result.get("evidence_details", []),
                        "llm_risk_level": llm_result.get("risk_level", "Unknown"),
                        "llm_risk_score": llm_result.get("risk_score", 0),
                        "llm_confidence": llm_result.get("confidence", "Unknown"),
                        "llm_seconds": round(llm_seconds, 4),
                        "llm_limitations": llm_result.get("limitations", ""),
                    }
                    append_checkpoint(checkpoint, record)
                    completed[cid] = record
                    wanted.remove(cid)
                    processed_now += 1
                    print(
                        f"[{len(completed)}/{len(selected_ids)}] {cid} | "
                        f"messages={len(conversation['messages'])} | "
                        f"baseline={len(baseline_lines)} | LLM={len(llm_lines)} | "
                        f"risk={record['llm_risk_level']} | "
                        f"{llm_seconds:.1f}s"
                    )
                element.clear()
                if not wanted:
                    break

        if wanted:
            raise RuntimeError(
                f"Could not locate {len(wanted)} selected conversation(s) in XML. "
                f"First missing ID: {sorted(wanted)[0]}"
            )

    # Rebuild reports from checkpoint so a resumed run produces complete outputs.
    records = [completed[cid] for cid in selected_ids if cid in completed]
    if len(records) != len(selected_ids):
        raise RuntimeError("Some selected conversations are still missing from checkpoint.")

    summary_rows = []
    conversation_rows = []
    audit_rows = []

    for model_key, model_name, prediction_key, time_key in [
        ("baseline", "Traditional rule-based baseline",
         "baseline_predicted_lines", "baseline_seconds"),
        ("llm", "Llama 3.2 3B contextual LLM",
         "llm_predicted_lines", "llm_seconds"),
    ]:
        total_actual, total_predicted = set(), set()
        total_matches = total_missed = total_unknown = 0
        durations = []
        for rec in records:
            actual = set(rec["actual_annotated_lines"])
            predicted = set(rec[prediction_key])
            m = metrics(actual, predicted)
            total_actual.update((rec["conversation_id"], x) for x in actual)
            total_predicted.update((rec["conversation_id"], x) for x in predicted)
            total_matches += m["matched_annotations"]
            total_missed += m["missed_annotations"]
            total_unknown += m["unannotated_predictions_unknown_status"]
            durations.append(rec[time_key])
        summary_rows.append({
            "approach": model_name,
            "conversations_processed": len(records),
            "positive_annotations": len(total_actual),
            "predicted_messages": len(total_predicted),
            "matched_annotations": total_matches,
            "missed_annotations": total_missed,
            "unannotated_predictions_unknown_status": total_unknown,
            "exploratory_positive_annotation_recall": round(
                total_matches / len(total_actual), 4
            ) if total_actual else "",
            "average_seconds_per_conversation": round(
                sum(durations) / len(durations), 3
            ) if durations else 0,
            "metric_warning": (
                "Positive-only labels: unmatched predictions are unknown; "
                "recall is exploratory annotation coverage only."
            ),
        })

    for rec in records:
        cid = rec["conversation_id"]
        actual = set(rec["actual_annotated_lines"])
        base = set(rec["baseline_predicted_lines"])
        llm = set(rec["llm_predicted_lines"])
        bm, lm = metrics(actual, base), metrics(actual, llm)
        conversation_rows.append({
            "conversation_id": cid,
            "message_count": rec["message_count"],
            **{f"baseline_{k}": v for k, v in bm.items()},
            **{f"llm_{k}": v for k, v in lm.items()},
            "llm_risk_level": rec["llm_risk_level"],
            "llm_risk_score_heuristic": rec["llm_risk_score"],
            "llm_confidence": rec["llm_confidence"],
            "llm_seconds": rec["llm_seconds"],
        })

        baseline_evidence = rec.get("baseline_evidence", {})
        llm_evidence_by_line = defaultdict(list)
        for item in rec.get("llm_evidence", []):
            llm_evidence_by_line[str(item.get("line_id", ""))].append(
                f"{item.get('pattern', '')}: {item.get('quote', '')}"
            )
        for line in sorted(actual | base | llm, key=lambda x: (int(x) if x.isdigit() else 10**12, x)):
            audit_rows.append({
                "conversation_id": cid,
                "line_id": line,
                "is_positive_ground_truth_annotation": int(line in actual),
                "baseline_predicted": int(line in base),
                "baseline_categories": "; ".join(baseline_evidence.get(line, [])),
                "llm_predicted": int(line in llm),
                "llm_evidence": " | ".join(llm_evidence_by_line.get(line, [])),
                "interpretation": (
                    "Matched positive annotation" if line in actual and (line in base or line in llm)
                    else "Positive annotation missed by both" if line in actual
                    else "Prediction on unannotated message; status unknown"
                ),
            })

    save_csv(REPORT_DIR / "pan12_problem2_v4_model_summary.csv", summary_rows)
    save_csv(REPORT_DIR / "pan12_problem2_v4_conversation_results.csv", conversation_rows)
    save_csv(REPORT_DIR / "pan12_problem2_v4_message_audit.csv", audit_rows)

    json_summary = {
        "dataset": "PAN12 Sexual Predator Identification Test Corpus",
        "task": "Problem 2 positive message annotations",
        "conversations_processed": len(records),
        "positive_annotations_processed": sum(len(r["actual_annotated_lines"]) for r in records),
        "summary": summary_rows,
        "limitations": [
            "Problem 2 labels are positive-only annotations.",
            "An unannotated message is not treated as a confirmed negative.",
            "Unannotated predictions are not counted as false positives.",
            "Accuracy, precision, specificity, F1, and false-positive rate are not estimable from these labels alone.",
            "Exploratory positive-annotation recall is annotation coverage, not validated real-world sensitivity.",
            "The LLM's heuristic risk score is not a probability or validated risk measure.",
        ],
    }
    (REPORT_DIR / "pan12_problem2_v4_evaluation_summary.json").write_text(
        json.dumps(json_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("EVALUATION REPORTS CREATED")
    print("=" * 65)
    for name in [
        "pan12_problem2_v4_model_summary.csv",
        "pan12_problem2_v4_conversation_results.csv",
        "pan12_problem2_v4_message_audit.csv",
        "pan12_problem2_v4_evaluation_summary.json",
        "pan12_problem2_v4_checkpoint.jsonl",
    ]:
        print(REPORT_DIR / name)
    print("\nSummary:")
    for row in summary_rows:
        print(
            f"- {row['approach']}: "
            f"{row['matched_annotations']}/{row['positive_annotations']} "
            f"annotation matches; exploratory annotation recall="
            f"{row['exploratory_positive_annotation_recall']}; "
            f"average time={row['average_seconds_per_conversation']}s"
        )
    print("\nThis report does not establish overall model accuracy.")
    print("Run the same command again to resume from the checkpoint.")


if __name__ == "__main__":
    main()

