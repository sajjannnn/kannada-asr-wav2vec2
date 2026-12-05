import argparse
import random
import time
import torch
import jiwer

from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForCTC
)

from asr_dataset import ASRDataset

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["validation", "test"],
    default="validation"
)

parser.add_argument(
    "--limit",
    type=int,
    default=100
)

args = parser.parse_args()

torch.set_num_threads(2)

processor = Wav2Vec2Processor.from_pretrained(
    "final_model"
)

model = Wav2Vec2ForCTC.from_pretrained(
    "final_model"
)

model.eval()

dataset = ASRDataset(args.split, processor)

if args.limit > 0:
    ids = random.Random(42).sample(
        range(len(dataset)),
        min(args.limit, len(dataset))
    )
else:
    ids = range(len(dataset))

references = []
predictions = []

total_audio = 0

start = time.perf_counter()

with torch.inference_mode():

    for i, idx in enumerate(ids, start=1):

        sample = dataset[idx]

        inputs = torch.tensor(
            sample["input_values"],
            dtype=torch.float32
        ).unsqueeze(0)

        logits = model(inputs).logits

        pred_ids = logits.argmax(dim=-1)

        prediction = processor.batch_decode(
            pred_ids
        )[0]

        reference = processor.decode(
            sample["labels"],
            group_tokens=False
        )

        predictions.append(prediction)
        references.append(reference)

        total_audio += len(
            sample["input_values"]
        ) / 16000

        if i % 25 == 0:
            print(
                f"Evaluated: {i}/{len(ids)}",
                flush=True
            )

elapsed = time.perf_counter() - start

print("\n===== EVALUATION RESULTS =====")

print("Dataset:", args.split)
print("Recordings evaluated:", len(ids))

print("WER:", round(
    jiwer.wer(references, predictions) * 100, 2
), "%")

print("CER:", round(
    jiwer.cer(references, predictions) * 100, 2
), "%")

print("Total audio duration:", round(total_audio, 2))
print("Evaluation time:", round(elapsed, 2))
print("Real-time factor:", round(elapsed / total_audio, 4))