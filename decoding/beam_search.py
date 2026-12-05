from pathlib import Path
from pyctcdecode import build_ctcdecoder

DATA = Path(__file__).resolve().parent / "lm_data"


def create_decoder(processor, use_lm=True, alpha=0.5, beta=1.0):

    vocab = processor.tokenizer.get_vocab()

    labels = [
        token
        for token, idx in sorted(
            vocab.items(),
            key=lambda x: x[1]
        )
    ]

    assert len(labels) == 65

    labels[processor.tokenizer.pad_token_id] = ""

    labels[
        vocab[processor.tokenizer.word_delimiter_token]
    ] = " "

    if not use_lm:
        return build_ctcdecoder(labels)

    return build_ctcdecoder(
        labels,
        kenlm_model_path=str(DATA / "kannada_3gram.arpa"),
        alpha=alpha,
        beta=beta
    )