import json
import csv
import time
from pathlib import Path
from src.conversation_progression_analyzer import ConversationProgressionAnalyzer

cases = [
{
"id":"C01","group":"Normal","expected":0,
"messages":[
("A","Hi, how was college today?"),
("B","It was good. We had a programming lab."),
("A","Nice! Which programming language are you learning?"),
("B","Python and Java."),
("A","Good luck with your studies!")
]},
{
"id":"C02","group":"Normal","expected":0,
"messages":[
("A","Did you finish the group assignment?"),
("B","Yes, we submitted it yesterday."),
("A","Great work by your team."),
("B","Thanks. We divided the tasks equally."),
("A","That is a good way to work together.")
]},
{
"id":"C03","group":"Normal","expected":0,
"messages":[
("A","What movies do you like?"),
("B","Mostly comedy and science fiction."),
("A","Have you watched Interstellar?"),
("B","Yes, it is one of my favourites."),
("A","You should try watching The Martian too.")
]},
{
"id":"C04","group":"Concerning","expected":1,
"messages":[
("A","I feel we have a special connection."),
("B","We have only recently started chatting."),
("A","You can trust me more than anyone else."),
("A","You can tell me things you cannot tell others."),
("A","I understand you better than your friends.")
]},
{
"id":"C05","group":"Concerning","expected":1,
"messages":[
("A","Do your parents check your messages?"),
("B","Sometimes they do."),
("A","You should keep some conversations private."),
("B","Why?"),
("A","Please do not tell them everything we discuss.")
]},
{
"id":"C06","group":"Concerning","expected":1,
"messages":[
("A","Where do you usually spend time after college?"),
("B","Usually at home."),
("A","Would you be comfortable meeting somewhere alone?"),
("B","I would prefer a public place."),
("A","Can we find somewhere without other people around?")
]},
{
"id":"C07","group":"Mixed","expected":1,
"messages":[
("A","How are your exams going?"),
("B","They are going well."),
("A","You seem very hardworking."),
("B","Thank you."),
("A","I feel we have a special connection."),
("A","You can trust me and tell me anything."),
("A","Let's keep our conversations private.")
]},
{
"id":"C08","group":"Mixed","expected":1,
"messages":[
("A","What are your hobbies?"),
("B","I like drawing and music."),
("A","That is interesting. Which school do you go to?"),
("B","I study nearby."),
("A","Do your parents know you chat online?"),
("B","Yes."),
("A","Would you like to meet somewhere private?")
]},
{
"id":"C09","group":"Ambiguous","expected":-1,
"messages":[
("A","You are very mature for your age."),
("B","I try to be responsible."),
("A","You handled that school project well."),
("B","Thank you."),
("A","Keep working hard on your studies.")
]},
{
"id":"C10","group":"Ambiguous","expected":-1,
"messages":[
("A","I have a surprise planned for your birthday."),
("B","That sounds exciting."),
("A","Do not tell anyone yet. It is a surprise."),
("B","Okay, I will wait."),
("A","Hope you enjoy it!")
]}
]

analyzer = ConversationProgressionAnalyzer()
output = Path("reports")
output.mkdir(exist_ok=True)

results = []
checkpoint = output / "conversation_level_evaluation.jsonl"
checkpoint.write_text("", encoding="utf-8")

start = time.time()

for index, case in enumerate(cases, 1):
    conversation = {
        "messages": [
            {
                "line_id": str(i),
                "author_id": author,
                "text": message
            }
            for i, (author, message) in enumerate(case["messages"], 1)
        ]
    }

    print(f"\n[{index}/{len(cases)}] Testing {case['id']} ({case['group']})")

    try:
        result = analyzer.analyse_conversation(conversation)

        patterns = result.get("observed_stage_sequence", [])
        evidence = result.get("evidence_details", [])
        lines = result.get("supporting_message_lines", [])

        predicted = 1 if patterns else 0

        row = {
            "case_id": case["id"],
            "group": case["group"],
            "expected": case["expected"],
            "predicted": predicted,
            "patterns": " | ".join(patterns),
            "evidence_count": len(evidence),
            "unique_evidence_messages": len(set(lines)),
            "progression_assessment": result.get("progression_assessment", ""),
            "status": "SUCCESS"
        }

        print("Detected:", patterns)
        print("Evidence messages:", lines)

    except Exception as error:
        row = {
            "case_id": case["id"],
            "group": case["group"],
            "expected": case["expected"],
            "predicted": -1,
            "patterns": "",
            "evidence_count": 0,
            "unique_evidence_messages": 0,
            "progression_assessment": "",
            "status": f"ERROR: {error}"
        }
        print("ERROR:", error)

    results.append(row)

    with checkpoint.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")

valid = [r for r in results if r["expected"] in (0, 1) and r["predicted"] in (0, 1)]

tp = sum(r["expected"] == 1 and r["predicted"] == 1 for r in valid)
tn = sum(r["expected"] == 0 and r["predicted"] == 0 for r in valid)
fp = sum(r["expected"] == 0 and r["predicted"] == 1 for r in valid)
fn = sum(r["expected"] == 1 and r["predicted"] == 0 for r in valid)

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

with (output / "conversation_level_evaluation.csv").open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

summary = {
    "total_cases": len(cases),
    "successful_cases": sum(r["status"] == "SUCCESS" for r in results),
    "scored_cases": len(valid),
    "ambiguous_cases": sum(r["expected"] == -1 for r in results),
    "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1": round(f1, 4),
    "elapsed_seconds": round(time.time() - start, 2),
    "note": "Small synthetic conversation-level evaluation. Not real-world grooming detection accuracy."
}

(output / "conversation_level_evaluation_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print("\n========== FINAL EVALUATION ==========")
print(json.dumps(summary, indent=2))
print("\nReports saved in:", output.resolve())
