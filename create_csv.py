import json
import csv
import unicodedata
from pathlib import Path
from collections import Counter

root = Path("IISc_RESPIN_train_kn_small")

with open(root / "meta_train_kn_small.json",
          encoding="utf-8") as f:
    data = json.load(f)

chars = Counter()
changed = 0

with open("data.csv", "w", encoding="utf-8",
          newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "path",
        "sentence",
        "speaker_id",
        "dialect",
        "duration"
    ])

    for item in data.values():

        original = item["text"]

        # Unicode normalization
        text = unicodedata.normalize("NFC", original)

        # Remove redundant whitespace
        text = " ".join(text.split())

        changed += original != text

        chars.update(text)

        writer.writerow([
            item["wav_path"],
            text,
            item["speaker_id"],
            item["dialect"],
            item["duration"]
        ])

print("CSV created successfully")
print("Total records:", len(data))
print("Normalized transcripts:", changed)
print("Unique characters:", len(chars))

print("\nNon-Kannada characters:")

for ch, count in chars.most_common():
    if not "\u0c80" <= ch <= "\u0cff":
        print(repr(ch), count)