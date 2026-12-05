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
from decoding.beam_search import create_decoder

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=100)
args = parser.parse_args()

torch.set_num_threads(2)

processor = Wav2Vec2Processor.from_pretrained("final_model")
model = Wav2Vec2ForCTC.from_pretrained("final_model")
model.eval()

dataset = ASRDataset("validation", processor)

ids = random.Random(42).sample(
    range(len(dataset)),
    min(args.limit, len(dataset))
)

beam = create_decoder(processor, use_lm=False)

beam_lm = create_decoder(
    processor,
    use_lm=True,
    alpha=0.5,
    beta=1.0
)

references = []

predictions = {
    "Greedy": [],
    "Beam search": [],
    "Beam search + KenLM": []
}

start = time.perf_counter()

with torch.inference_mode():
    for i, idx in enumerate(ids, start=1):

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

        references.append(reference)

        predictions["Greedy"].append(
            processor.batch_decode(
                logits.argmax(dim=-1)
            )[0]
        )

        predictions["Beam search"].append(
            beam.decode(scores, beam_width=25)
        )

        predictions["Beam search + KenLM"].append(
            beam_lm.decode(scores, beam_width=25)
        )

        if i % 10 == 0:
            print(f"Evaluated: {i}/{len(ids)}", flush=True)

print("\n===== DECODER COMPARISON =====")
print("Recordings:", len(ids))

for name, texts in predictions.items():

    wer = jiwer.wer(references, texts) * 100
    cer = jiwer.cer(references, texts) * 100

    print(f"\n{name}")
    print(f"WER: {wer:.2f}%")
    print(f"CER: {cer:.2f}%")

elapsed = time.perf_counter() - start

print(f"\nTotal evaluation time: {elapsed:.2f} seconds")