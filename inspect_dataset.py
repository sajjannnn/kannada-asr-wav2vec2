import json
import wave
from pathlib import Path
from collections import Counter

root = Path("IISc_RESPIN_train_kn_small")

with open(root / "meta_train_kn_small.json", encoding="utf-8") as f:
    data = json.load(f)

missing = []
invalid = []
empty = []
dialects = Counter()
speakers = set()
duration = 0

for uid, item in data.items():
    path = root / item["wav_path"]

    dialects[item["dialect"]] += 1
    speakers.add(item["speaker_id"])

    if not item.get("text", "").strip():
        empty.append(uid)

    if not path.is_file():
        missing.append(uid)
        continue

    try:
        with wave.open(str(path), "rb") as audio:
            sr = audio.getframerate()
            duration += audio.getnframes() / sr

            if (
                sr != 16000
                or audio.getnchannels() != 1
                or audio.getsampwidth() != 2
                or audio.getnframes() == 0
            ):
                invalid.append(uid)

    except (wave.Error, OSError, EOFError):
        invalid.append(uid)

print("Metadata entries:", len(data))
print("WAV files:", sum(1 for _ in root.rglob("*.wav")))
print("Unique speakers:", len(speakers))
print("Total audio hours:", round(duration / 3600, 2))
print("Dialect distribution:", dict(dialects))
print("Missing audio files:", len(missing))
print("Invalid audio files:", len(invalid))
print("Empty transcripts:", len(empty))

print("\nSample metadata:")
print(json.dumps(next(iter(data.values())),
                 indent=2, ensure_ascii=False))