# Kannada Speech-to-Text System | Wav2Vec2 + KenLM

An end-to-end Automatic Speech Recognition (ASR) project for Kannada, built by fine-tuning Wav2Vec2 on the IISc RESPIN corpus. The project includes scalable, on-demand audio preprocessing, custom CTC tokenization, speaker-independent dataset splitting, memory-efficient transformer training, and experimental language-model-assisted decoding.

**Author:** Sajjan Kumar · [GitHub](https://github.com/sajjannnn)

**Model weights, trained KenLM model, and results:** Google Drive release link pending (replace this line with the public release URL before publishing).

## Highlights

| Component | Details |
| --- | --- |
| Dataset | IISc RESPIN S1.0 Kannada (train_kn_small) |
| Recordings | 85,800 |
| Audio duration | 164.83 hours |
| Speakers | 1,859 |
| Dialects | 5 |
| Acoustic model | facebook/wav2vec2-base |
| Parameters | 94.4 million |
| Vocabulary | 65 CTC tokens |
| Training | 17,109 optimizer steps; one epoch |
| Decoder | Greedy, CTC beam search, and CTC beam search with a KenLM trigram language model |

## Architecture

```mermaid
flowchart TD
    A[RESPIN Kannada audio and metadata] --> B[Dataset inspection and transcript normalization]
    B --> C[Speaker-disjoint train, validation and test split]
    C --> D[Custom CTC vocabulary and processor]
    D --> E[On-demand audio preprocessing and dynamic padding]
    E --> F[Wav2Vec2 fine-tuning with CTC loss]
    F --> G[Acoustic logits]
    C --> H[Training transcripts]
    H --> I[KenLM trigram language model]
    G --> J[Greedy decoding]
    G --> K[CTC beam search]
    G --> L[CTC beam search with KenLM]
    I --> L
    J --> M[WER and CER evaluation]
    K --> M
    L --> M
```

## Results

### Full test set — 8,966 recordings

| Decoding method | WER ↓ | CER ↓ |
| --- | ---: | ---: |
| Greedy decoding | 42.98% | 9.05% |
| CTC beam search | 42.51% | 8.91% |
| CTC beam search + KenLM | **12.60%** | **3.68%** |

KenLM-assisted decoding reduced WER by approximately **70.67% relative to greedy decoding on this test split**. However, 99.83% of the test recordings have transcripts seen during training. This improvement is specific to the evaluated corpus and should not be interpreted as generalization to arbitrary unseen text.

![Decoder comparison on the full test set](results/test_decoder_comparison.png)

### Unseen-transcript subset — 15 recordings

| Decoding method | WER ↓ | CER ↓ |
| --- | ---: | ---: |
| Greedy decoding | 38.41% | 8.56% |
| CTC beam search | **37.80%** | **8.11%** |
| CTC beam search + KenLM | 42.07% | 8.56% |

On this small subset, greedy decoding achieved a WER of approximately **0.384** and a CER of **0.086**. KenLM increased word error rate, highlighting the limitations of training an in-domain language model on repeated transcripts.

![Unseen-transcript decoder comparison](results/unseen_transcript_comparison.png)

These 15 recordings come from the same corpus, not an independent external benchmark. The speaker-disjoint split does not imply transcript-disjoint evaluation. An independent, transcript-disjoint benchmark is needed to establish generalization.

### Training progression

![CTC training loss](results/training_loss.png)

Training loss decreased from 15.69 at the first logged step to approximately 0.49 at the final logged step. The plot reports logged CTC losses and a rolling average rather than treating loss as a percentage or accuracy.

![Validation WER and CER during training](results/validation_metrics.png)

Validation error rates improved over the course of training. The validation plot uses the original logged units, while the test tables report percentages.

### Decoder hyperparameter tuning

A 256-recording validation subset was used for 11 experiments over language model weight (alpha), word insertion score (beta), and beam width. Acoustic logits were cached to avoid repeating model inference for every configuration.

| Parameter | Selected value |
| --- | ---: |
| Alpha | 0.5 |
| Beta | 1.0 |
| Beam width | 50 |
| Validation WER | 11.96% |
| Validation CER | 3.25% |

The greedy baseline on this same validation subset was 41.72% WER and 8.67% CER.

![Decoder hyperparameter tuning](results/decoder_tuning.png)

## Dataset and preprocessing

The IISc RESPIN Kannada release contains parallel read speech and text from five dialects across agriculture and banking domains. Audio is recorded at 16 kHz, 16-bit, mono WAV.

| Split | Recordings | Original speaker IDs |
| --- | ---: | ---: |
| Train | 68,455 | 1,485 |
| Validation | 8,379 | 184 |
| Test | 8,966 | 190 |
| Total | 85,800 | 1,859 |

The data pipeline:

- Validates metadata, WAV headers, audio availability, and non-empty transcripts.
- Normalizes Kannada transcripts and constructs metadata CSV files.
- Uses a deterministic, dialect-aware, speaker-disjoint split (seed 42).
- Constructs a 65-token vocabulary from training transcripts, including the word delimiter, unknown token, and CTC blank/padding token.
- Loads and processes waveforms on demand instead of materializing all features in RAM.
- Dynamically pads audio and label sequences; padded label positions are masked with -100.

No missing audio files, invalid WAV files, empty transcripts, or overlapping original speaker IDs were found during the dataset checks.

## Model training

The pretrained Wav2Vec2-base acoustic model was adapted using a new Kannada CTC output head. Its convolutional feature encoder was frozen, leaving approximately 90.2 million trainable parameters.

| Training property | Configuration |
| --- | --- |
| Framework | PyTorch and Hugging Face Transformers |
| Accelerator | NVIDIA Tesla T4 (Google Colab) |
| Precision | FP32 |
| Per-device batch size | 1 |
| Gradient accumulation | 4 |
| Gradient checkpointing | Enabled |
| Learning rate | 1e-4 |
| Training epochs | 1 |
| Selected training recordings | 68,435 (after duration filtering) |
| Optimizer steps | 17,109 |
| Checkpointing | Resumable training with Google Drive storage |

Training was resumed from checkpoint 12,500 after a runtime interruption, and the final model was exported for local inference.

## Repository structure

```text
kannada-asr-wav2vec2/
├── inspect_dataset.py
├── create_csv.py
├── split_dataset.py
├── create_tokenizer.py
├── setup_processor.py
├── test_processor.py
├── asr_dataset.py
├── data_collator.py
├── model_setup.py
├── train_smoke_test.py
├── train.py
├── inference.py
├── evaluate_model.py
├── generate_results.py
├── vocab.json
├── wav2vec2-kannada-processor/
├── decoding/
│   ├── prepare_kenlm_corpus.py
│   ├── train_kenlm.py
│   ├── beam_search.py
│   ├── test_decoder.py
│   ├── evaluate_decoder.py
│   ├── tune_decoder.py
│   ├── analyze_overlap.py
│   ├── final_evaluation.py
│   ├── test_results.json
│   └── tuning_results.json
└── results/
    ├── training_loss.png
    ├── validation_metrics.png
    ├── test_decoder_comparison.png
    ├── unseen_transcript_comparison.png
    └── decoder_tuning.png
```

Large audio datasets, model weights, temporary artifacts, and language model files are stored separately from Git.

## Getting started

### 1. Clone and create an environment

Python 3.12 is recommended. The experiments used Transformers 4.57.6 and, for local decoding, NumPy 1.26.4 and pyctcdecode 0.5.0. The commands below are a starting environment rather than a fully locked dependency specification.

```bash
git clone https://github.com/sajjannnn/kannada-asr-wav2vec2.git
cd kannada-asr-wav2vec2

conda create -n kannada_asr python=3.12 -y
conda activate kannada_asr

python -m pip install torch "transformers==4.57.6" "numpy==1.26.4" \
  datasets accelerate evaluate jiwer pandas soundfile librosa matplotlib
```

For optional KenLM decoding:

```bash
python -m pip install "pyctcdecode==0.5.0" kenlm
```

KenLM installation can require a C++ compiler, CMake and appropriate system development libraries. GPU users should install a PyTorch build that matches their supported CUDA configuration.

### 2. Download the model release

Download the release folder from the Google Drive link at the top of this README. Place its contents in the following locations:

| Release artifact | Required repository location |
| --- | --- |
| final_model/ | final_model/ |
| language_model/kannada_3gram.arpa | decoding/lm_data/kannada_3gram.arpa |
| language_model/kannada_3gram.binary | decoding/lm_data/kannada_3gram.binary |
| training_results/trainer_state.json | trainer_state.json (for graph regeneration) |

The final model folder contains the model weights (`model.safetensors`) and the associated model, processor and tokenizer configuration files. Greedy inference does not require KenLM, the training dataset, or a GPU.

### 3. Transcribe your own audio (greedy decoding)

Place a 16 kHz mono WAV file named `sample.wav` in the repository root. This example loads the downloadable fine-tuned model and performs CPU inference without requiring the training corpus.

```bash
python - <<'PY'
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

processor = Wav2Vec2Processor.from_pretrained("final_model")
model = Wav2Vec2ForCTC.from_pretrained("final_model").eval()

audio, sr = sf.read("sample.wav", dtype="float32")
if audio.ndim != 1 or sr != 16000:
    raise ValueError("Expected 16 kHz mono WAV audio.")

inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
with torch.inference_mode():
    logits = model(input_values=inputs.input_values).logits

print(processor.batch_decode(logits.argmax(dim=-1))[0])
PY
```

Greedy decoding is the recommended default; KenLM is an optional experimental decoder for in-domain speech.

## Reproduce the evaluation

For corpus evaluation, download the same IISc RESPIN Kannada release and extract it into the repository root as `IISc_RESPIN_train_kn_small/`.

- [Official RESPIN corpus page](http://spiredatasets.iisc.ac.in/respinCorpus)
- [Kannada small release archive](https://objectstore.e2enetworks.net/respin-dataset-neurips/respin/kannada/IISc_RESPIN_train_kn_small.tar.gz)

The compressed dataset is approximately 15.36 GB; allow additional disk space for extraction. This archive is a public distribution of the release; access availability may change.

Prepare metadata and the deterministic splits:

```bash
python inspect_dataset.py
python create_csv.py
python split_dataset.py
```

With the trained model installed, run the baseline evaluation:

```bash
python inference.py
python evaluate_model.py --split validation --limit 100
```

With KenLM files installed under `decoding/lm_data/`, run the decoder experiments:

```bash
python -m decoding.test_decoder
python -m decoding.evaluate_decoder --limit 100
python -m decoding.tune_decoder --limit 256
python -m decoding.analyze_overlap
python -m decoding.final_evaluation
```

The full evaluation script produces aggregate metrics for the overall, seen-transcript and unseen-transcript test subsets in `decoding/test_results.json`. Use the `unseen.greedy` entry for the greedy unseen-transcript result. Reproducing these results requires the original corpus, identical split and normalization logic, and the released model weights. The release does not bundle a separate external evaluation dataset.

To regenerate the figures, place the released `trainer_state.json` in the repository root and use the saved result JSON files:

```bash
python generate_results.py
```

Figures are saved in `results/`.

### Retrain the model (optional)

```bash
python create_tokenizer.py
python setup_processor.py
python test_processor.py
python asr_dataset.py
python data_collator.py
python model_setup.py
python train_smoke_test.py
```

Training uses a GPU and the original dataset. Review the dataset paths, training parameters, and checkpoint output directory in `train.py` before running it in Google Colab or another GPU environment:

```bash
python -u train.py
```

To rebuild the language model, prepare the training-only text corpus and use the compiled KenLM tools (configure their paths in the script as needed):

```bash
python -m decoding.prepare_kenlm_corpus
python -m decoding.train_kenlm
```

## Limitations and future work

- Speaker-independent splits are not transcript-independent: 8,951 of 8,966 test recordings have transcripts found in the training split.
- The unseen-transcript subset contains only 15 recordings. It is too small to establish reliable real-world generalization.
- KenLM can improve recognition of familiar sentence patterns but can also bias decoding against unfamiliar text.
- Greedy WER remains relatively high, and the current system is a research/engineering prototype rather than a production-ready ASR service.
- Future work: a larger external benchmark, a more diverse language model corpus, transcript-disjoint decoder tuning, and broader cross-domain evaluation.

## Technologies

Python · PyTorch · Hugging Face Transformers · Wav2Vec2 · CTC · KenLM · pyctcdecode · NumPy · SoundFile · JiWER · Matplotlib · Google Colab

## Acknowledgments and data attribution

This project uses the **RESPIN S1.0 Kannada speech corpus**, created by the Indian Institute of Science (IISc), Bengaluru (2024), and released under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/), as stated in the dataset README.

Credit to IISc SPIRE Lab, the RESPIN contributors, dataset speakers, Navana Tech, and the project supporters. The original corpus is not redistributed in this repository. The base acoustic checkpoint is [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base). See the original dataset and pretrained model terms for applicable attribution and use conditions.

## References

- [Wav2Vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477)
- [KenLM toolkit](https://github.com/kpu/kenlm)
- [pyctcdecode](https://github.com/kensho-technologies/pyctcdecode)
- [IISc RESPIN corpus](http://spiredatasets.iisc.ac.in/respinCorpus)
