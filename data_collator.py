from transformers import Wav2Vec2Processor
from asr_dataset import ASRDataset


class DataCollatorCTC:

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):

        # Extract audio inputs
        inputs = [
            {"input_values": f["input_values"]}
            for f in features
        ]

        # Extract transcript labels
        labels = [
            {"input_ids": f["labels"]}
            for f in features
        ]

        # Dynamically pad audio
        batch = self.processor.feature_extractor.pad(
            inputs,
            padding=True,
            return_tensors="pt"
        )

        # Dynamically pad labels
        label_batch = self.processor.tokenizer.pad(
            labels,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        # Ignore padded labels during loss calculation
        batch["labels"] = label_batch["input_ids"].masked_fill(
            label_batch["attention_mask"].ne(1),
            -100
        )

        return batch


if __name__ == "__main__":

    processor = Wav2Vec2Processor.from_pretrained(
        "wav2vec2-kannada-processor"
    )

    dataset = ASRDataset("train", processor)
    collator = DataCollatorCTC(processor)

    samples = [dataset[i] for i in range(3)]

    batch = collator(samples)

    print("Original audio lengths:",
          [len(s["input_values"]) for s in samples])

    print("Original label lengths:",
          [len(s["labels"]) for s in samples])

    print("Batch input shape:",
          batch["input_values"].shape)

    print("Batch label shape:",
          batch["labels"].shape)

    print("Ignored label positions:",
          (batch["labels"] == -100).sum().item())

    for i, sample in enumerate(samples):
        n = len(sample["labels"])

        assert batch["labels"][i, :n].tolist() == sample["labels"]
        assert (batch["labels"][i, n:] == -100).all()

        n = len(sample["input_values"])
        assert (batch["input_values"][i, n:] == 0).all()

    print("Data collator test: PASSED")