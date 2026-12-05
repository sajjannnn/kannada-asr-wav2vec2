import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from asr_dataset import ASRDataset
from data_collator import DataCollatorCTC


def create_model(processor):

    model = Wav2Vec2ForCTC.from_pretrained(
        "facebook/wav2vec2-base",
        vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id,
        bos_token_id=None,
        eos_token_id=None,
        ctc_loss_reduction="mean"
    )

    # Freeze convolutional feature encoder
    model.freeze_feature_encoder()

    return model


if __name__ == "__main__":

    torch.manual_seed(42)

    processor = Wav2Vec2Processor.from_pretrained(
        "wav2vec2-kannada-processor"
    )

    model = create_model(processor)

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total)
    print("Trainable parameters:", trainable)
    print("Frozen parameters:", total - trainable)
    print("Vocabulary size:", model.config.vocab_size)
    print("CTC blank ID:", model.config.pad_token_id)

    assert model.config.vocab_size == 65

    assert model.config.pad_token_id == (
        processor.tokenizer.pad_token_id
    )

    # Move model to GPU
    assert torch.cuda.is_available()
    model = model.to("cuda")

    dataset = ASRDataset("train", processor)
    collator = DataCollatorCTC(processor)

    # Prepare a single recording
    batch = collator([dataset[0]])

    batch = {
        k: v.to("cuda")
        for k, v in batch.items()
    }

    # Perform a forward pass
    model.eval()

    with torch.no_grad():
        output = model(**batch)

    print("Input shape:", batch["input_values"].shape)
    print("Logits shape:", output.logits.shape)
    print("CTC loss:", output.loss.item())

    assert torch.isfinite(output.loss)
    assert output.logits.shape[-1] == 65

    print("Model forward pass: PASSED")