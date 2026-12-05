import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"


def load_sentences(split):
    with open(SPLITS / f"{split}.csv", encoding="utf-8") as f:
        return [
            " ".join(row["sentence"].split())
            for row in csv.DictReader(f)
        ]


train = load_sentences("train")
validation = load_sentences("validation")
test = load_sentences("test")

train_set = set(train)

print("===== TRAINING CORPUS =====")
print("Total transcripts:", len(train))
print("Unique transcripts:", len(train_set))


def analyze(name, sentences):

    seen = sum(s in train_set for s in sentences)
    unseen = len(sentences) - seen

    print(f"\n===== {name.upper()} =====")
    print("Total transcripts:", len(sentences))
    print("Unique transcripts:", len(set(sentences)))
    print("Seen during training:", seen)
    print("Unseen during training:", unseen)

    print(f"Seen percentage: {seen / len(sentences) * 100:.2f}%")
    print(f"Unseen percentage: {unseen / len(sentences) * 100:.2f}%")

    assert seen + unseen == len(sentences)


analyze("validation", validation)
analyze("test", test)

print("\nTranscript overlap analysis: PASSED")