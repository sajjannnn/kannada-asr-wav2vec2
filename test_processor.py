import csv
import wave
import numpy as np
from pathlib import Path
from transformers import Wav2Vec2Processor

root = Path("IISc_RESPIN_train_kn_small")

processor = Wav2Vec2Processor.from_pretrained(
    "wav2vec2-kannada-processor"
)

# Select first training sample
with open("data/splits/train.csv",
          encoding="utf-8") as f:
    row = next(csv.DictReader(f))

path = root / row["path"]
text = row["sentence"]

# Load audio
with wave.open(str(path), "rb") as audio:
    sr = audio.getframerate()

    assert sr == 16000
    assert audio.getnchannels() == 1
    assert audio.getsampwidth() == 2

    raw = audio.readframes(audio.getnframes())

# Convert PCM integers into floating-point values
speech = np.frombuffer(raw, dtype="<i2")
speech = speech.astype(np.float32) / 32768.0

# Process audio
inputs = processor(
    speech,
    sampling_rate=sr
).input_values[0]

# Process transcript
labels = processor.tokenizer(text).input_ids

decoded = processor.tokenizer.decode(
    labels, group_tokens=False
)

print("===== AUDIO =====")
print("Sampling rate:", sr)
print("Duration:", len(speech) / sr)
print("Original samples:", len(speech))
print("Processed samples:", len(inputs))
print("Original mean:", np.mean(speech))
print("Normalized mean:", np.mean(inputs))
print("Normalized std:", np.std(inputs))
print("First 10 input values:", inputs[:10])

print("\n===== TRANSCRIPT =====")
print("Original text:", text)
print("Labels:", labels)
print("Total labels:", len(labels))
print("Decoded text:", decoded)

# Verification
assert len(inputs) == len(speech)
assert np.isfinite(inputs).all()
assert decoded == text
assert processor.tokenizer.unk_token_id not in labels

print("\nAudio and transcript verification: PASSED")