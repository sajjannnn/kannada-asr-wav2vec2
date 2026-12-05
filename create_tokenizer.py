import csv
import json
from collections import Counter

chars = Counter()

# Build vocabulary using training data only
with open("data/splits/train.csv",
          encoding="utf-8") as f:

    for row in csv.DictReader(f):
        chars.update(row["sentence"])

# Replace spaces with word delimiter
chars.pop(" ", None)

assert "|" not in chars

tokens = sorted(chars)

# Add special tokens
tokens.extend(["|", "[UNK]", "[PAD]"])

vocab = {
    token: idx
    for idx, token in enumerate(tokens)
}

# Save vocabulary
with open("vocab.json", "w",
          encoding="utf-8") as f:

    json.dump(vocab, f,
              ensure_ascii=False, indent=2)

print("Vocabulary created successfully")
print("Kannada characters:", len(chars))
print("Vocabulary size:", len(vocab))

# Check unseen characters in validation and test
for split in ["validation", "test"]:

    unknown = Counter()

    with open(f"data/splits/{split}.csv",
              encoding="utf-8") as f:

        for row in csv.DictReader(f):
            for ch in row["sentence"]:
                if ch != " " and ch not in vocab:
                    unknown[ch] += 1

    print(f"{split} unknown characters:",
          dict(unknown))