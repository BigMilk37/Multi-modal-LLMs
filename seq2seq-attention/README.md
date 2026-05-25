# Seq2seq Machine Translation with Attention

A PyTorch implementation of encoder-decoder sequence-to-sequence models for Russian-to-English machine translation, built from scratch. The project covers a baseline GRU-based seq2seq model and an attentive model with additive (Bahdanau-style) attention, trained on hotel and hostel descriptions.

Developed as part of the AIRI curriculum, based on the [NLP Course for You](https://lena-voita.github.io/nlp_course.html) by Elena Voita.

---

## Overview

The pipeline progresses from a basic encoder-decoder to a full attention mechanism:

1. **Vocabulary** — BPE-tokenized vocab with `<BOS>`, `<EOS>`, `<UNK>` and matrix conversion utilities.
2. **Basic Model** — Single GRU encoder/decoder with no attention. Target: BLEU > 10.
3. **Attentive Model** — Bidirectional GRU encoder with additive attention at every decoder step. Target: BLEU > 20.
4. **Attention Visualization** — Heatmap of per-step attention weights over source tokens.

---

## Architecture

### Basic Model (`BasicModel`)

```
Encoder: GRU(emb_size=64, hid_size=128)
         Last valid hidden state -> Linear -> decoder initial state

Decoder: GRUCell(emb_size, hid_size)
         Linear(hid_size, vocab_size) -> logits
```

### Attentive Model (`AttentiveModel`)

```
Encoder: Bidirectional GRU(emb_size=64, hid_size=128)
         -> encoder sequence [batch, time, 2*hid_size]
         Last valid state -> Linear(2*hid_size, hid_size) -> decoder h0

Decoder: At each step t:
         attn_response, attn_probs = AttentionLayer(enc_seq, h_t, mask)
         GRUCell([emb(y_{t-1}); attn_response], h_t) -> h_{t+1}
         Linear(hid_size, vocab_size) -> logits
```

### Additive Attention (`AttentionLayer`)

Score each encoder position against the current decoder state:

$$a_t = \text{linear}_{\text{out}}\left(\tanh\left(\text{linear}_e(h_t^e) + \text{linear}_d(h^d)\right)\right)$$

$$p_t = \frac{e^{a_t}}{\sum_\tau e^{a_\tau}}, \qquad \text{attn} = \sum_t p_t \cdot h_t^e$$

Padding positions are masked with $-\infty$ before softmax.

### Training Loss

Token-level cross-entropy averaged over all non-padding tokens (including BOS and first EOS):

$$\mathcal{L} = \frac{1}{|D|} \sum_{X,Y \in D} \sum_{y_t \in Y} -\log p(y_t \mid y_1, \ldots, y_{t-1}, X, \theta)$$

---

## Repository Structure

```
├── seq2seq.py                  # BasicModel, AttentiveModel, AttentionLayer
├── vocab.py                    # Vocab class with BPE tokenization utilities
├── training1.py                # Training loops, loss, BLEU evaluation
├── attention_visualization.py  # Attention heatmap generation
├── run.py                      # Unit test runner
├── setup.sh                    # Environment setup and data download
├── data/
│   ├── train.bpe.ru            # BPE-tokenized Russian training data
│   └── train.bpe.en            # BPE-tokenized English training data
└── outputs/
    ├── basic_model_checkpoint.pt
    ├── attentive_model_checkpoint.pt
    ├── basic_model_metrics.png
    ├── attentive_model_metrics.png
    └── attention_map_*.png
```

---

## Installation

```bash
bash setup.sh
pip install torch numpy scikit-learn sacrebleu matplotlib bokeh tqdm
```

---

## Training

```bash
# Train baseline GRU encoder-decoder (target: BLEU > 10)
python training1.py basic

# Train attentive model (target: BLEU > 20)
python training1.py attentive
```

Both scripts save the best checkpoint (by dev BLEU) to `outputs/` and log training loss and BLEU curves.

**Hyperparameters**

| Parameter | Value |
|---|---|
| Embedding size | 64 |
| Hidden size | 128 |
| Attention size | 128 |
| Batch size | 32 |
| Steps | 25,000 |
| Optimizer | Adam, lr=1e-3 |
| Dev set size | 3,000 sentences |

---

## Attention Visualization

After training the attentive model, generate attention heatmaps:

```bash
python attention_visualization.py
```

Saves `outputs/attention_map_1.png`, `attention_map_2.png`, `attention_map_3.png` — one per sampled translation. Each heatmap shows which source tokens the model attends to when generating each target token.

---

## Unit Tests

```bash
./run.py unittest vocab
./run.py unittest basic_decode
./run.py unittest loss
./run.py unittest basic_training
./run.py unittest attention_layer
./run.py unittest attentive_model
./run.py unittest attentive_training
```
