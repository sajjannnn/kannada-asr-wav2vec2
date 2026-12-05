import torch
import jiwer

from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForCTC
)

from asr_dataset import ASRDataset
from decoding.beam_search import create_decoder

torch.set_num_threads(2)

processor = Wav2Vec2Processor.from_pretrained("final_model")
model = Wav2Vec2ForCTC.from_pretrained("final_model")

model.eval()

dataset = ASRDataset("validation", processor)
sample = dataset[0]

inputs = torch.tensor(
    sample["input_values"],
    dtype=torch.float32
).unsqueeze(0)

with torch.inference_mode():
    logits = model(inputs).logits

reference = processor.decode(
    sample["labels"],
    group_tokens=False
)

greedy = processor.batch_decode(
    logits.argmax(dim=-1)
)[0]

scores = logits[0].cpu().numpy()

beam_decoder = create_decoder(
    processor,
    use_lm=False
)

beam = beam_decoder.decode(
    scores,
    beam_width=25
)

lm_decoder = create_decoder(
    processor,
    use_lm=True
)

beam_lm = lm_decoder.decode(
    scores,
    beam_width=25
)

print("Logits shape:", scores.shape)
print("\nExpected:", reference)

for name, prediction in [
    ("Greedy", greedy),
    ("Beam search", beam),
    ("Beam search + KenLM", beam_lm)
]:
    print(f"\n{name}:")
    print("Prediction:", prediction)
    print("WER:", round(jiwer.wer(reference, prediction) * 100, 2))
    print("CER:", round(jiwer.cer(reference, prediction) * 100, 2))

print("\nDecoder smoke test: PASSED")