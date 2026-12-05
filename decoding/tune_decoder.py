import argparse
import itertools
import json
import random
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

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=256)
args = parser.parse_args()

assert args.limit > 0

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent.parent

processor = Wav2Vec2Processor.from_pretrained(
    ROOT / "final_model"
)

model = Wav2Vec2ForCTC.from_pretrained(
    ROOT / "final_model"
)

model.eval()

dataset = ASRDataset("validation", processor)

ids = random.Random(42).sample(
    range(len(dataset)),
    min(args.limit, len(dataset))
)

references = []
cached_logits = []
greedy_predictions = []

# Stage 1: Cache acoustic logits

print("Caching acoustic logits...", flush=True)

start = time.perf_counter()

with torch.inference_mode():

    for i, idx in enumerate(ids, start=1):

        sample = dataset[idx]

        inputs = torch.tensor(
            sample["input_values"],
            dtype=torch.float32
        ).unsqueeze(0)

        logits = model(inputs).logits

        cached_logits.append(
            logits[0].cpu().numpy().copy()
        )

        references.append(
            processor.decode(
                sample["labels"],
                group_tokens=False
            )
        )

        greedy_predictions.append(
            processor.batch_decode(
                logits.argmax(dim=-1)
            )[0]
        )

        if i % 25 == 0 or i == len(ids):
            print(
                f"Cached: {i}/{len(ids)}",
                flush=True
            )

cache_size = sum(x.nbytes for x in cached_logits)

print(f"Cache size: {cache_size / 1024**2:.2f} MiB")
print(f"Caching time: {time.perf_counter() - start:.2f}s")

greedy_wer = jiwer.wer(
    references, greedy_predictions
) * 100

greedy_cer = jiwer.cer(
    references, greedy_predictions
) * 100

print(f"Greedy WER: {greedy_wer:.2f}%")
print(f"Greedy CER: {greedy_cer:.2f}%")

# Stage 2: Initialize KenLM decoder

decoder = create_decoder(
    processor,
    use_lm=True
)

results = []


def evaluate(alpha, beta, width):

    decoder.reset_params(
        alpha=alpha,
        beta=beta
    )

    start = time.perf_counter()

    predictions = [
        decoder.decode(
            scores,
            beam_width=width
        )
        for scores in cached_logits
    ]

    wer = jiwer.wer(references, predictions) * 100
    cer = jiwer.cer(references, predictions) * 100

    elapsed = time.perf_counter() - start

    result = {
        "alpha": alpha,
        "beta": beta,
        "beam_width": width,
        "wer": wer,
        "cer": cer,
        "decoding_time": elapsed
    }

    results.append(result)

    print(
        f"Alpha={alpha} | Beta={beta} | "
        f"Beam={width} | WER={wer:.2f}% | "
        f"CER={cer:.2f}% | Time={elapsed:.2f}s",
        flush=True
    )

    return result


def rank(result):
    return (
        result["wer"],
        result["cer"],
        result["beam_width"]
    )


# Stage 3: Tune alpha and beta

print("\n===== ALPHA AND BETA TUNING =====")

alphas = [0.3, 0.5, 0.8]
betas = [0.0, 0.5, 1.0]

for alpha, beta in itertools.product(alphas, betas):
    evaluate(alpha, beta, 25)

best = min(results, key=rank)

print("\nBest alpha-beta combination:")
print(best)

# Stage 4: Tune beam width

print("\n===== BEAM WIDTH TUNING =====")

for width in [10, 50]:
    evaluate(
        best["alpha"],
        best["beta"],
        width
    )

# Stage 5: Select best configuration

results.sort(key=rank)

best = results[0]

print("\n===== BEST CONFIGURATION =====")

print("Alpha:", best["alpha"])
print("Beta:", best["beta"])
print("Beam width:", best["beam_width"])
print(f"WER: {best['wer']:.2f}%")
print(f"CER: {best['cer']:.2f}%")

# Stage 6: Save experimental results

output = {
    "split": "validation",
    "samples": len(ids),
    "seed": 42,
    "greedy_wer": greedy_wer,
    "greedy_cer": greedy_cer,
    "best_config": best,
    "all_results": results
}

path = ROOT / "decoding" / "tuning_results.json"

with open(path, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4)

print("\nExperiments completed:", len(results))
print("Results saved at:", path)
print("Decoder hyperparameter tuning: PASSED")