import random
import numpy as np
import torch
import jiwer

from pathlib import Path
from torch.utils.data import Subset

from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2Processor,
    set_seed
)

from transformers.trainer_utils import get_last_checkpoint

from asr_dataset import ASRDataset
from data_collator import DataCollatorCTC
from model_setup import create_model


set_seed(42)

assert torch.cuda.is_available()

OUTPUT_DIR = Path(
    "/content/drive/MyDrive/kannada_asr_training"
)

assert OUTPUT_DIR.is_dir()

# Load processor and model
processor = Wav2Vec2Processor.from_pretrained(
    "wav2vec2-kannada-processor"
)

model = create_model(processor)

# Load datasets
train = ASRDataset("train", processor)
val = ASRDataset("validation", processor)

# Filter unusually long or short training recordings
ids = [
    i for i, row in enumerate(train.rows)
    if 1 <= float(row["duration"]) <= 20
]

print("Original training samples:", len(train))
print("Selected training samples:", len(ids))
print("Excluded samples:", len(train) - len(ids))

train = Subset(train, ids)

# Small reproducible validation subset
# Full validation will be performed separately
val_ids = random.Random(42).sample(
    range(len(val)), 256
)

val = Subset(val, val_ids)

collator = DataCollatorCTC(processor)

# Reduce evaluation memory consumption
def preprocess_logits(logits, labels):

    if isinstance(logits, tuple):
        logits = logits[0]

    return logits.argmax(dim=-1)


# Calculate WER and CER
def compute_metrics(pred):

    pad_id = processor.tokenizer.pad_token_id

    pred_ids = np.where(
        pred.predictions == -100,
        pad_id,
        pred.predictions
    )

    label_ids = np.where(
        pred.label_ids == -100,
        pad_id,
        pred.label_ids
    )

    predictions = processor.batch_decode(
        pred_ids
    )

    references = processor.batch_decode(
        label_ids,
        group_tokens=False
    )

    return {
        "wer": jiwer.wer(references, predictions),
        "cer": jiwer.cer(references, predictions)
    }


# Training configuration
args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=1,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,

    learning_rate=1e-4,
    warmup_steps=500,
    optim="adamw_torch",

    fp16=False,
    bf16=False,
    max_grad_norm=1.0,

    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    eval_strategy="steps",
    eval_steps=2000,
    eval_accumulation_steps=16,

    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,

    logging_steps=50,
    logging_nan_inf_filter=False,

    remove_unused_columns=False,
    dataloader_num_workers=0,
    report_to="none",

    seed=42
)

# Initialize trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train,
    eval_dataset=val,
    data_collator=collator,
    processing_class=processor,
    compute_metrics=compute_metrics,
    preprocess_logits_for_metrics=preprocess_logits
)

# Check for previous training checkpoints
checkpoint = get_last_checkpoint(str(OUTPUT_DIR))

if checkpoint:
    print("Resuming training from:", checkpoint)
else:
    print("Starting fresh training")

# Start training
result = trainer.train(
    resume_from_checkpoint=checkpoint
)

# Save final model
final_dir = OUTPUT_DIR / "final_model"

trainer.save_model(str(final_dir))
processor.save_pretrained(str(final_dir))

trainer.save_metrics("train", result.metrics)
trainer.save_state()

print("\nTraining completed successfully")
print("Final model saved at:", final_dir)