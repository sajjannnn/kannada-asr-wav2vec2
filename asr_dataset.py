import csv
import wave
import numpy as np
from pathlib import Path
from transformers import Wav2Vec2Processor


class ASRDataset:

    def __init__(self, split, processor):

        self.root = Path("IISc_RESPIN_train_kn_small")
        self.processor = processor

        with open(
            f"data/splits/{split}.csv",
            encoding="utf-8"
        ) as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):

        row = self.rows[idx]
        path = self.root / row["path"]

        # Load audio
        with wave.open(str(path), "rb") as audio:
            sr = audio.getframerate()
            frames = audio.getnframes()
            raw = audio.readframes(frames)

            assert sr == 16000
            assert audio.getnchannels() == 1
            assert audio.getsampwidth() == 2
            assert len(raw) == frames * 2

        speech = np.frombuffer(raw, dtype="<i2")
        speech = speech.astype(np.float32) / 32768.0

        # Normalize audio
        inputs = self.processor(
            speech,
            sampling_rate=sr
        ).input_values[0]

        # Tokenize transcript
        labels = self.processor.tokenizer(
            row["sentence"]
        ).input_ids

        return {
            "input_values": inputs,
            "labels": labels
        }


if __name__ == "__main__":

    processor = Wav2Vec2Processor.from_pretrained(
        "wav2vec2-kannada-processor"
    )

    train = ASRDataset("train", processor)
    val = ASRDataset("validation", processor)
    test = ASRDataset("test", processor)

    print("Training samples:", len(train))
    print("Validation samples:", len(val))
    print("Test samples:", len(test))

    sample = train[0]

    print("Input shape:", sample["input_values"].shape)
    print("Labels:", sample["labels"])

    assert np.isfinite(sample["input_values"]).all()
    assert len(sample["labels"]) > 0

    print("Dataset smoke test: PASSED")