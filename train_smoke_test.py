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

# Load processor
processor = Wav2Vec2Processor.from_pretrained(
    "wav2vec2-kannada-processor"
)

# Initialize pretrained model
model = create_model(processor)

# Load training dataset
dataset = ASRDataset("train", processor)

# Select 32 short recordings
ids = [
    i for i, row in enumerate(dataset.rows)
    if 1 <= float(row["duration"]) <= 10
][:32]

assert len(ids) == 32

train = Subset(dataset, ids)

collator = DataCollatorCTC(processor)

# Training configuration
args = TrainingArguments(
    output_dir="outputs/smoke_test",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=5,
    learning_rate=1e-4,
    optim="adamw_torch",

    # Numerical stability
    fp16=False,
    bf16=False,
    max_grad_norm=1.0,

    # Memory optimization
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

# Initialize trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train,
    data_collator=collator
)

# Store weights before training
before = model.lm_head.weight.detach().cpu().clone()

torch.cuda.reset_peak_memory_stats()

# Start training
result = trainer.train()

# Retrieve updated weights
after = model.lm_head.weight.detach().cpu()

# Verify training
assert math.isfinite(result.training_loss)
assert torch.isfinite(after).all()
assert not torch.equal(before, after)

# Verify gradient stability
norms = [
    x["grad_norm"]
    for x in trainer.state.log_history
    if "grad_norm" in x
]

print("\n===== TRAINING VERIFICATION =====")

print("Training loss:", result.training_loss)
print("Optimizer steps:", trainer.state.global_step)
print("Model weights updated: YES")

print(
    "Peak GPU memory (GiB):",
    round(torch.cuda.max_memory_allocated() / 1024**3, 2)
)

print("\nGradient norms:")

for i, norm in enumerate(norms, start=1):
    print(f"Step {i}: {norm}")

assert len(norms) == 5
assert all(math.isfinite(n) for n in norms)
assert trainer.state.global_step == 5

print("\nGradient stability: PASSED")
print("Training smoke test: PASSED")