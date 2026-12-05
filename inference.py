import time
import torch
import jiwer

from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForCTC
)

from asr_dataset import ASRDataset

MODEL_PATH = "final_model"

# Load our fine-tuned model and processor
processor = Wav2Vec2Processor.from_pretrained(
    MODEL_PATH
)

model = Wav2Vec2ForCTC.from_pretrained(
    MODEL_PATH
)

model.eval()

# Limit CPU threads
torch.set_num_threads(2)

# Load unseen test recordings
dataset = ASRDataset("test", processor)

sample = dataset[0]

inputs = torch.tensor(
    sample["input_values"],
    dtype=torch.float32
).unsqueeze(0)

start = time.perf_counter()

# Perform inference
with torch.inference_mode():
    logits = model(inputs).logits

# Greedy CTC decoding
pred_ids = torch.argmax(logits, dim=-1)

prediction = processor.batch_decode(
    pred_ids
)[0]

reference = processor.decode(
    sample["labels"],
    group_tokens=False
)

elapsed = time.perf_counter() - start

print("\n===== INFERENCE RESULT =====")

print("Expected:", reference)
print("Predicted:", prediction)

print("WER:", round(
    jiwer.wer(reference, prediction) * 100, 2
), "%")

print("CER:", round(
    jiwer.cer(reference, prediction) * 100, 2
), "%")

print("Audio duration:", len(
    sample["input_values"]
) / 16000, "seconds")

print("Inference time:", round(elapsed, 2), "seconds")