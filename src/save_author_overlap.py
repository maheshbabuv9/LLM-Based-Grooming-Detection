from pathlib import Path
import csv

train_file = next(
    Path("dataset/raw/pan12/training").rglob("*predators*.txt")
)

test_file = next(
    Path("dataset/raw/pan12/test").rglob("*groundtruth-problem1*")
)

train_ids = {
    x.strip()
    for x in train_file.read_text(encoding="utf-8").splitlines()
    if x.strip()
}

test_ids = {
    x.strip()
    for x in test_file.read_text(encoding="utf-8").splitlines()
    if x.strip()
}

overlap = sorted(train_ids & test_ids)

output_file = Path("reports/author_overlap.csv")

with open(output_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Overlapping Predator Author ID"])

    for author_id in overlap:
        writer.writerow([author_id])

print("Overlapping author IDs:", len(overlap))
print("Report saved to:", output_file)