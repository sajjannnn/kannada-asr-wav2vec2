from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor
)

tokenizer = Wav2Vec2CTCTokenizer(
    "vocab.json",
    unk_token="[UNK]",
    pad_token="[PAD]",
    word_delimiter_token="|",
    bos_token=None,
    eos_token=None
)

feature_extractor = Wav2Vec2FeatureExtractor(
    feature_size=1,
    sampling_rate=16000,
    padding_value=0.0,
    do_normalize=True,
    return_attention_mask=False
)

processor = Wav2Vec2Processor(
    feature_extractor=feature_extractor,
    tokenizer=tokenizer
)

processor.save_pretrained(
    "wav2vec2-kannada-processor"
)

# Verify processor
text = "ನಮಸ್ಕಾರ"
ids = processor.tokenizer(text).input_ids

decoded = processor.tokenizer.decode(
    ids, group_tokens=False
)

assert text == decoded
assert len(processor.tokenizer) == 65

print("Processor created successfully")
print("Vocabulary size:", len(processor.tokenizer))
print("Original text:", text)
print("Token IDs:", ids)
print("Decoded text:", decoded)
print("Verification: PASSED")