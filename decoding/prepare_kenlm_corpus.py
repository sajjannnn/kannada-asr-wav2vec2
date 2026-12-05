import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

output = ROOT / "decoding" / "lm_data"
output.mkdir(exist_ok=True)

sentences = []

with open(ROOT / "data/splits/train.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        text = " ".join(row["sentence"].split())

        if text:
            sentences.append(text)

assert len(sentences) == 68455

path = output / "corpus.txt"

with open(path, "w", encoding="utf-8") as f:
    for sentence in sentences:
        f.write(sentence + "\n")

print("Total sentences:", len(sentences))
print("Unique sentences:", len(set(sentences)))
print("Total words:", sum(len(s.split()) for s in sentences))
print("Corpus saved at:", path)
print("Corpus preparation: PASSED")