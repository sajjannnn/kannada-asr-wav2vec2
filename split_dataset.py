import csv
import random
from pathlib import Path
from collections import defaultdict, Counter

random.seed(42)

with open("data.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

speakers = defaultdict(set)
groups = defaultdict(list)

# Group recordings by speaker
for row in rows:
    sid = row["speaker_id"]
    speakers[sid].add(row["dialect"])
    groups[sid].append(row)

# Verify each speaker belongs to one dialect
assert all(len(d) == 1 for d in speakers.values())

dialects = defaultdict(list)

for sid, ds in speakers.items():
    dialects[next(iter(ds))].append(sid)

splits = {
    "train": set(),
    "validation": set(),
    "test": set()
}

# Split speakers separately within each dialect
for dialect, ids in sorted(dialects.items()):
    ids.sort()
    random.shuffle(ids)

    n = len(ids)
    a = int(n * 0.8)
    b = a + int(n * 0.1)

    splits["train"].update(ids[:a])
    splits["validation"].update(ids[a:b])
    splits["test"].update(ids[b:])

# Verify zero speaker leakage
assert splits["train"].isdisjoint(splits["test"])
assert splits["train"].isdisjoint(splits["validation"])
assert splits["validation"].isdisjoint(splits["test"])

out = Path("data/splits")
out.mkdir(parents=True, exist_ok=True)

total = 0

for name, ids in splits.items():

    records = []

    for sid in sorted(ids):
        for row in groups[sid]:
            row = row.copy()

            # Remove punctuation for speech recognition
            text = row["sentence"].translate(
                str.maketrans("", "", ",.?")
            )

            row["sentence"] = " ".join(text.split())

            assert row["sentence"]

            records.append(row)

    random.shuffle(records)

    with open(out / f"{name}.csv", "w",
              encoding="utf-8", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    total += len(records)

    print(f"\n{name.upper()}")
    print("Speakers:", len(ids))
    print("Recordings:", len(records))
    print("Dialects:", dict(
        Counter(r["dialect"] for r in records)
    ))

assert total == len(rows)

print("\nTotal recordings:", total)
print("Speaker leakage: 0")
print("Dataset splitting completed")