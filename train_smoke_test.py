import math
import torch
from torch.utils.data import Subset
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2Processor,
    set_seed
)

from asr_dataset import ASRDataset
from data_collator import DataCollatorCTC
from model_setup import create_model

set_seed(42)

assert torch.cuda.is_available()

processor = Wav2Vec2Processor.from_pretrained(
    "wav2vec2-kannada-processor"
)

model = create_model(processor)

dataset = ASRDataset("train", processor)

# Select short recordings for initial testing
ids = [
    i for i, row in enumerate(dataset.rows)
    if 1 <= float(row["duration"]) <= 10
][:32]

assert len(ids) == 32

train = Subset(dataset, ids)

collator = DataCollatorCTC(processor)

args = TrainingArguments(
    output_dir="outputs/smoke_test",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=5,
    learning_rate=1e-4,
    optim="adamw_torch",
    fp16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },
    logging_steps=1,
    logging_nan_inf_filter=False,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=0,
    seed=42
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train,
    data_collator=collator
)

# Record weights before training
before = model.lm_head.weight.detach().cpu().clone()

torch.cuda.reset_peak_memory_stats()

# Start actual training
result = trainer.train()

after = model.lm_head.weight.detach().cpu()

# Verify training
assert math.isfinite(result.training_loss)
assert torch.isfinite(after).all()
assert not torch.equal(before, after)

print("Training loss:", result.training_loss)
print("Optimizer steps:", trainer.state.global_step)
print("Model weights updated: YES")

print(
    "Peak GPU memory (GiB):",
    round(torch.cuda.max_memory_allocated() / 1024**3, 2)
)

print("Training smoke test: PASSED")