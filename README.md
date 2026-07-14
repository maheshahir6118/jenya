# Generative AI with LSTM - Text Generation

This repository contains a PyTorch-based text generation system utilizing a Long Short-Term Memory (LSTM) network. The model is trained on William Shakespeare's works, learning to generate coherent Shakespearean text from any arbitrary seed input.

## Table of Contents
1. [Project Architecture](#project-architecture)
2. [Tokenization Choice: Character-level vs Word-level](#tokenization-choice-character-level-vs-word-level)
3. [Folder Structure](#folder-structure)
4. [Installation & Setup](#installation--setup)
5. [Usage Instructions](#usage-instructions)
    - [Training the Model](#training-the-model)
    - [Generating Text](#generating-text)
6. [Decoding the Generation Parameters (Temperature)](#decoding-the-generation-parameters-temperature)
7. [Hyperparameter & Architecture Experiments](#hyperparameter--architecture-experiments)
8. [Sample Generated Output](#sample-generated-output)

---

## Project Architecture

The architecture consists of three sequential layers:
1. **Embedding Layer**: Projects the sparse token index space into a dense vector space ($d=128$).
2. **LSTM Stack**: A multi-layer Recurrent Neural Network with gate mechanisms (forget gate, input gate, cell state, output gate) to model long-range sequential structure. Our default model uses a 2-layer LSTM with hidden size $H=256$ and $20\%$ dropout between layers.
3. **Linear Layer**: Maps the final LSTM hidden state output at step $T$ to vocabulary logits ($V$).

```
Input Sequence [x_1, x_2, ..., x_L]
       │
       ▼
 [ Embedding Layer ] ──► Vectors [v_1, v_2, ..., v_L]
       │
       ▼
  [ LSTM Layer 1 ] (Hidden size H=256, with Dropout=0.2)
       │
       ▼
  [ LSTM Layer 2 ] (Hidden size H=256)
       │ (Take final step hidden state h_L)
       ▼
  [ Linear Layer ] ──► Logits for each vocabulary token
       │
       ▼
[ Softmax Activation ] ──► Probability distribution over tokens
```

---

## Tokenization Choice: Character-level vs Word-level

This codebase supports **both** tokenization methods via the `--token_type` command-line argument:
- **Character-level Tokenization** (Recommended for medium CPU setups):
  - *Pros*: Extremely small vocabulary size ($\approx 40$ to $70$ tokens for cleaned text). Softmax calculations are fast, requiring minimal GPU/CPU RAM. The model learns to spell and form grammar completely from scratch, which is highly impressive.
  - *Cons*: Sequences must be longer to capture sentence-level dependencies.
- **Word-level Tokenization**:
  - *Pros*: Doesn't need to learn spelling, only sentence structure. Can form coherent phrases faster.
  - *Cons*: Vocabulary size is huge (often $>10,000$ unique words), making embedding tables massive and the final softmax projection computationally heavy to train on CPUs.

---

## Folder Structure

```
E:\jenya\
├── src/
│   ├── utils.py          # Data downloading, cleaning, tokenization, dataset class
│   ├── model.py          # PyTorch LSTM network model definition
│   ├── train.py          # Training, validation loop, early stopping, and checkpointing
│   └── generate.py       # Inference script using temperature-based sampling
├── checkpoints/          # Saved model best_model.pth and tokenizer.json (auto-generated)
├── data/                 # Raw datasets (auto-generated)
├── requirements.txt      # Python dependencies
├── text_generator.ipynb  # Interactive tutorial notebook
└── README.md             # This document
```

---

## Installation & Setup

1. Make sure Python 3.10+ is installed on your system.
2. Initialize and activate a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Instructions

### Training the Model
Train the model by running the `train.py` script. The script downloads the dataset, processes the text, splits the data (90% training, 10% validation), performs early stopping, and periodically logs validation loss.

```bash
python src/train.py --token_type char --seq_length 100 --epochs 20 --batch_size 128
```

Key arguments:
- `--token_type`: `char` or `word`
- `--seq_length`: Sliding window size (default: `100` characters)
- `--step`: Striding offset for sliding windows (default: `3`)
- `--embedding_dim`: Vector size for embeddings (default: `128`)
- `--hidden_dim`: Size of LSTM hidden states (default: `256`)
- `--num_layers`: Depth of LSTM stack (default: `2`)
- `--patience`: Early stopping limit (default: `5` epochs)
- `--keep_punctuation`: Prevent stripping of commas, periods, etc.

### Generating Text
Once a model is trained and saved in `checkpoints/best_model.pth`, generate new text with the `generate.py` script:

```bash
python src/generate.py --seed "first citizen" --length 400 --temp 0.7
```

---

## Decoding the Generation Parameters (Temperature)

We use **Temperature Scaling** during decoding. When generating, the model outputs log-odds (logits) $z_i$ for each token. We divide logits by the temperature $T$ before running softmax:

$$P(x_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

- **Low Temperature ($T \le 0.3$)**: The model is conservative and always chooses high-probability tokens. This yields perfect spelling but repetitive, loop-prone text.
- **Medium Temperature ($T \approx 0.7$)**: The sweet spot. Combines creativity with structural cohesion.
- **High Temperature ($T \ge 1.2$)**: The model selects low-probability tokens. The output is highly diverse, creative, but contains spelling mistakes and non-words.

---

## Hyperparameter & Architecture Experiments

The model's quality is highly dependent on hyperparameters:
- **Deeper LSTMs (3 Layers vs 1 Layer)**: A 3-layer model captures Shakespearean sub-plots and complex phrasing better but increases training time by ~50% and requires a dropout of at least 0.3 to prevent overfitting.
- **Hidden Dimension (512 vs 256)**: Increasing the hidden layer capacity yields higher coherence over long paragraphs, but runs slower.
- **Sequence Length**: Window size $<50$ characters causes the model to lose context in mid-sentence, while window size $>150$ characters results in cleaner structure but requires a higher learning rate and more data epochs to capture sequence relationships.

---

## Dataset
- **Shakespeare's Works** (Source: [Project Gutenberg / Karpathy Char-RNN](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt))
- Download instructions: Handled automatically by the project scripts, or manually downloaded and placed under `data/shakespeare.txt`.
