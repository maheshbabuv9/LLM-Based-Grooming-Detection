from pathlib import Path

# Locate training and test predator lists
train_file = next(
    Path("dataset/raw/pan12/training").rglob("*predators*.txt")
)

test_file = next(
    Path("dataset/raw/pan12/test").rglob("*groundtruth-problem1*")
)

# Load author IDs
train_ids = {
    line.strip()
    for line in train_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
}

test_ids = {
    line.strip()
    for line in test_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
}

# Find overlapping and separate IDs
overlap = train_ids.intersection(test_ids)

print("\n========== AUTHOR OVERLAP ANALYSIS ==========")
print("Training predator IDs:", len(train_ids))
print("Test predator IDs:", len(test_ids))
print("Overlapping predator IDs:", len(overlap))
print("Training-only predator IDs:", len(train_ids - test_ids))
print("Test-only predator IDs:", len(test_ids - train_ids))
print("============================================")