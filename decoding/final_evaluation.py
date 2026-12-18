import csv
import json
import time
import torch
import jiwer

from pathlib import Path
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForCTC
)

from asr_dataset import ASRDataset
from decoding.beam_search import create_decoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "decoding" / "lm_data"

PREDICTIONS = DATA / "test_predictions.jsonl"
RESULTS = ROOT / "decoding" / "test_results.json"

ALPHA = 0.5
BETA = 1.0
BEAM_WIDTH = 50

torch.set_num_threads(2)

# Stage 1: Load training transcripts

with open(
    ROOT / "data/splits/train.csv",
    encoding="utf-8"
) as f:
    train_sentences = {
        " ".join(row["sentence"].split())
        for row in csv.DictReader(f)
    }

# Stage 2: Load model and test dataset

processor = Wav2Vec2Processor.from_pretrained(
    ROOT / "final_model"
)

model = Wav2Vec2ForCTC.from_pretrained(
    ROOT / "final_model"
)

model.eval()

dataset = ASRDataset("test", processor)

assert len(dataset) == 8966

# Stage 3: Initialize decoders

beam_decoder = create_decoder(
    processor,
    use_lm=False
)

lm_decoder = create_decoder(
    processor,
    use_lm=True,
    alpha=ALPHA,
    beta=BETA
)

# Stage 4: Recover previously evaluated recordings

records = []

if PREDICTIONS.exists():

    with PREDICTIONS.open(encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(records) <= len(dataset)

    for i, record in enumerate(records):
        assert record["index"] == i
        assert record["path"] == dataset.rows[i]["path"]

start_index = len(records)

print("Total test recordings:", len(dataset))
print("Already evaluated:", start_index)
print("Remaining:", len(dataset) - start_index)

start = time.perf_counter()

# Stage 5: Evaluate recordings

with PREDICTIONS.open("a", encoding="utf-8") as f:

    with torch.inference_mode():

        for idx in range(start_index, len(dataset)):

            sample = dataset[idx]

            inputs = torch.tensor(
                sample["input_values"],
                dtype=torch.float32
            ).unsqueeze(0)

            logits = model(inputs).logits
            scores = logits[0].cpu().numpy()

            reference = processor.decode(
                sample["labels"],
                group_tokens=False
            )

            transcript = " ".join(
                dataset.rows[idx]["sentence"].split()
            )

            record = {
                "index": idx,
                "path": dataset.rows[idx]["path"],
                "seen": transcript in train_sentences,
                "reference": reference,

                "greedy": processor.batch_decode(
                    logits.argmax(dim=-1)
                )[0],

                "beam": beam_decoder.decode(
                    scores,
                    beam_width=BEAM_WIDTH
                ),

                "beam_lm": lm_decoder.decode(
                    scores,
                    beam_width=BEAM_WIDTH
                )
            }

            records.append(record)

            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

            f.flush()

            if (idx + 1) % 100 == 0 or idx + 1 == len(dataset):

                print(
                    f"Evaluated: {idx + 1}/{len(dataset)}",
                    flush=True
                )

# Stage 6: Separate evaluation groups

assert len(records) == len(dataset)

seen = [r for r in records if r["seen"]]
unseen = [r for r in records if not r["seen"]]

assert len(seen) == 8951
assert len(unseen) == 15

# Stage 7: Calculate metrics

def evaluate_group(name, group):

    print(f"\n===== {name.upper()} =====")
    print("Recordings:", len(group))

    references = [r["reference"] for r in group]

    results = {
        "recordings": len(group)
    }

    for method in ["greedy", "beam", "beam_lm"]:

        predictions = [r[method] for r in group]

        wer = jiwer.wer(references, predictions) * 100
        cer = jiwer.cer(references, predictions) * 100

        results[method] = {
            "wer": wer,
            "cer": cer
        }

        print(f"\n{method}:")
        print(f"WER: {wer:.2f}%")
        print(f"CER: {cer:.2f}%")

    return results


summary = {
    "split": "test",
    "configuration": {
        "alpha": ALPHA,
        "beta": BETA,
        "beam_width": BEAM_WIDTH
    },
    "overall": evaluate_group("Overall test", records),
    "seen": evaluate_group("Seen transcripts", seen),
    "unseen": evaluate_group("Unseen transcripts", unseen)
}

# Stage 8: Save final results

with RESULTS.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

elapsed = time.perf_counter() - start

print(f"\nCurrent session time: {elapsed:.2f}s")
print("Results saved at:", RESULTS)
print("Final test evaluation: PASSED")